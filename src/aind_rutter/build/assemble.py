"""RuntimeBundle + build_runtime_from_config orchestrator."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import trimesh
from aind_anatomical_utils.coordinate_systems import convert_coordinate_system
from aind_mri_utils.reticle_calibrations import find_probe_angle

from aind_rutter.build.calibration import load_calibrations
from aind_rutter.build.canonicalize import (
    CanonicalizationRuntime,
    _apply_canonicalization_mesh,
    _apply_canonicalization_points,
    _resolve_canon_model_to_runtime,
    _resolve_scene_node_transform,
)
from aind_rutter.build.chem_shift import ChemShiftContext, _should_apply_chem
from aind_rutter.build.loaders import GeometryOut, load_geometry
from aind_rutter.build.reducers import _REDUCER_REGISTRY, EmptyReductionError
from aind_rutter.build.transforms import compile_all_transforms
from aind_rutter.config import (
    NO_RECORDING_ARRAY,
    ArcRigModel,
    AssetSpecModel,
    BaseSpecModel,
    ConfigModel,
    HeadMountModel,
    MaterialModel,
    ResourceModel,
    TargetSpecModel,
)
from aind_rutter.config.templates import merge_dict_shallow
from aind_rutter.domain.catalog import AssetCatalog, AssetSpec, Material, TargetSpec
from aind_rutter.domain.enums import Kind, Role
from aind_rutter.domain.plan import PlanningState, ProbePlan, RegionRef
from aind_rutter.domain.probe_kinds import RecordingGeometry, pivot_from_shank_tips
from aind_rutter.domain.rig import ArcRig, JointRange, Kinematics
from aind_rutter.domain.scene import NodeInstance, Scene, resolve_base_geometry
from aind_rutter.domain.transforms import (
    AffineTransform,
    Float3,
    MeshTransformable,
    PointsTransformable,
)

logger = logging.getLogger(__name__)


def build_subject_from_rig(model: HeadMountModel) -> AffineTransform:
    """Build an AffineTransform rotation from a HeadMountModel.

    The model carries an axis-angle in subject-LPS basis. When the angle
    is zero (default), returns identity.
    """
    angle_deg = float(model.angle_deg)
    if abs(angle_deg) < 1e-12:
        return AffineTransform.identity()
    axis = np.asarray(model.axis_LPS, dtype=np.float64)
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        return AffineTransform.identity()
    axis = axis / n
    angle_rad = np.deg2rad(angle_deg)
    # Rodrigues' formula. R = I + sin(θ)K + (1-cos(θ))K² where K is the
    # cross-product matrix of `axis`.
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    R = (
        np.eye(3, dtype=np.float64)
        + np.sin(angle_rad) * K
        + (1.0 - np.cos(angle_rad)) * (K @ K)
    )
    return AffineTransform(rotation=R)


def _material_from_model(m: MaterialModel) -> Material:
    return Material(
        name=m.name,
        color_hex_str=m.color,
        opacity=m.opacity,
        wireframe=m.wireframe,
        visible=m.visible,
        point_size=m.point_size,
    )


def resolve_material_for_spec(
    spec_like,  # AssetSpecModel or TargetSpecModel (post-template-merge)
    registry: dict[str, MaterialModel],  # config.materials
) -> "Material":
    base = registry.get(spec_like.material_ref) if spec_like.material_ref else None
    base_d = base.model_dump(exclude_unset=True) if base else None
    over_d = (
        spec_like.material.model_dump(exclude_unset=True)
        if spec_like.material
        else None
    )
    merged = merge_dict_shallow(base_d, over_d)
    mm = MaterialModel(**(merged or {}))
    return _material_from_model(mm)


@dataclass(frozen=True)
class RuntimeBundle:
    # Catalog after loading/canonicalizing
    asset_catalog: AssetCatalog  # runtime AssetSpec (with Mesh/PointsTransformable)
    targets_pts: dict[str, np.ndarray]  # key -> (N,3) points in LPS mm
    # Scene ready to render
    scene: Scene
    plan_state: PlanningState


def _base_spec_kwargs_from_model(
    m: BaseSpecModel,
    material_models: dict[str, MaterialModel] = {},
) -> dict[str, Any]:
    material = resolve_material_for_spec(m, material_models)
    return dict(
        key=m.key,
        kind=m.kind.value,  # "mesh" | "points" | "lines"
        role=m.role,
        default_material=material,
        metadata=dict(m.metadata),
        collidable=resolve_collidable(m),
        pivot_LPS=np.array(m.pivot_LPS, float) if m.pivot_LPS else None,
        bbox_hint=np.array(m.bbox_hint, float) if m.bbox_hint else None,
    )


def _load_geo(
    spec: BaseSpecModel,
    chem: ChemShiftContext,
    canon: Optional[CanonicalizationRuntime],
) -> Optional[GeometryOut]:
    if not (spec.src and spec.loader):
        return None

    loader_kwargs = spec.loader_kwargs or {}
    geo = load_geometry(Path(spec.src), loader=spec.loader, **loader_kwargs)

    if isinstance(geo, trimesh.Trimesh):
        if canon:
            geo = _apply_canonicalization_mesh(
                geo,
                canon.source_space,
                canon.scale_to_mm,
                canon.transform_file_to_canonical,
            )
        if _should_apply_chem(spec, chem):
            tf = chem.pt_transform_for_ppm(spec.chem_shift_ppm)
            shifted = tf.apply_to(geo.vertices)
            geo = trimesh.Trimesh(vertices=shifted, faces=geo.faces, process=False)
        return geo

    if isinstance(geo, np.ndarray):
        if canon:
            geo = _apply_canonicalization_points(
                geo,
                canon.source_space,
                canon.scale_to_mm,
                canon.transform_file_to_canonical,
            )
        if _should_apply_chem(spec, chem):
            tf = chem.pt_transform_for_ppm(spec.chem_shift_ppm)
            geo = tf.apply_to(geo)
        return geo

    if isinstance(geo, dict):
        # Named point collection (e.g. fcsv). Already in LPS; skip
        # canonicalization. Chem shift still governed by config policy.
        if _should_apply_chem(spec, chem):
            tf = chem.pt_transform_for_ppm(spec.chem_shift_ppm)
            geo = {k: tf.apply_to(v) for k, v in geo.items()}
        return geo

    raise TypeError(f"Unexpected geometry type from loader: {type(geo)}")


def load_asset_geometry(
    cfg: ConfigModel, key: str, *, loader: str | None = None
) -> Optional[GeometryOut]:
    """An asset's canonical geometry, read with ``loader`` in place of its own.

    The asset's source, loader arguments, canonicalization and chemical shift
    apply either way, so one source can be read as a mesh and as points that
    share its frame.
    """
    model = next(a for a in cfg.assets if a.key == key)
    if loader is not None:
        model = model.model_copy(update={"loader": loader})
    canon = _resolve_canon_model_to_runtime(
        model, cfg, compile_all_transforms(cfg.transforms)
    )
    return _load_geo(model, ChemShiftContext.from_config(cfg), canon)


# --- asset builder ------------------------------------------------------------


def _default_probe_pivot_local(
    a: AssetSpecModel,
    geo: GeometryOut,
) -> Optional[np.ndarray]:
    """Auto-derive ``pivot_LPS`` for a probe asset: ``(centroid_x, centroid_y,
    active_center_mm)`` where the centroid is computed from the canonicalized
    mesh's shank tips (any direction) and ``active_center_mm`` is looked up
    from :data:`RECORDING_GEOMETRY` for the kind suffix.

    Returns ``None`` if the asset is not a probe, the kind isn't registered,
    or the mesh has no detectable shank tips.
    """
    from aind_rutter.domain.pose import detect_shank_tips_local

    if not is_probe_spec(a):
        return None
    if not isinstance(geo, trimesh.Trimesh):
        return None
    geom = resolve_recording(a)
    if geom is None:
        return None
    tips = detect_shank_tips_local(geo)
    if tips.shape[0] == 0:
        # No pivot rather than one on the axis: a caller with no tips should
        # fall back deliberately, not silently target the probe's origin.
        return None
    return pivot_from_shank_tips(tips, geom.active_center_mm)


def resolve_collidable(m) -> bool:
    """Whether this asset gets an FCL body; unset means it does not."""
    return bool(getattr(m, "collidable", None))


def is_probe_spec(a) -> bool:
    """Whether this asset is a probe."""
    return a.role is Role.PROBE


def resolve_recording(a) -> RecordingGeometry | None:
    """The probe's recording geometry, or ``None`` when it has no array.

    An explicit ``recording:`` block wins; otherwise the built-in table answers
    for the kind. A kind in neither is refused at config validation, so nothing
    here has to guess.
    """
    from aind_rutter.domain.probe_kinds import RECORDING_GEOMETRY

    declared = getattr(a, "recording", None)
    if declared == NO_RECORDING_ARRAY:
        return None
    if declared is not None:
        return RecordingGeometry(
            active_ranges_mm=tuple(tuple(r) for r in declared.active_ranges_mm),
            shank_pitch_mm=float(declared.shank_pitch_mm),
        )
    if not is_probe_spec(a) or not isinstance(a.key, str):
        return None
    return RECORDING_GEOMETRY.get(a.key.split(":", 1)[-1])


def build_asset_spec(
    a: AssetSpecModel,
    base_kwargs: dict[str, Any],
    chem: ChemShiftContext,
    canon: Optional[CanonicalizationRuntime],
) -> AssetSpec:
    mesh_tf: MeshTransformable | None = None
    pts_tf: PointsTransformable | None = None

    geo = _load_geo(a, chem, canon)
    if a.kind == Kind.MESH:
        if not isinstance(geo, trimesh.Trimesh):
            raise TypeError(f"Asset '{a.key}' loader returned points but kind=MESH")
        mesh_tf = MeshTransformable(geo)
    elif a.kind == Kind.POINTS:
        if isinstance(geo, trimesh.Trimesh):
            raise TypeError(f"Asset '{a.key}' loader returned mesh but kind=POINTS")
        pts_tf = PointsTransformable(geo)
    elif a.kind == Kind.LINES:
        raise NotImplementedError("kind='lines' not implemented in loader")

    # Auto-compute kinematic pivot for probe assets (unless the user
    # set ``pivot_LPS`` explicitly in config). Pivot lives in the
    # canonicalized local frame; per-frame planning poses then place
    # this point at the user-selected target.
    if base_kwargs.get("pivot_LPS") is None:
        default_pivot = _default_probe_pivot_local(a, geo)
        if default_pivot is not None:
            base_kwargs = {**base_kwargs, "pivot_LPS": default_pivot}

    return AssetSpec(
        **base_kwargs,
        recording=resolve_recording(a),
        source_path=Path(a.src) if a.src else None,
        loader=a.loader,
        loader_kwargs=dict(a.loader_kwargs or {}),
        mesh=mesh_tf,
        points=pts_tf,
    )


def build_target_spec(
    t: TargetSpecModel,
    runtime_assets: dict[str, AssetSpec],
    base_kwargs: dict[str, Any],
    chem: ChemShiftContext,
    canon: Optional[CanonicalizationRuntime] = None,
    reducer_registry: dict[str, Callable[..., np.ndarray]] = _REDUCER_REGISTRY,
    resource_registry: dict[str, GeometryOut] = {},
) -> tuple[TargetSpec, np.ndarray]:
    # Targets must be non-collidable by default; enforce here (even if config forgot).
    base_kwargs["collidable"] = False

    # Resolve points (explicit file or derived by reducer)
    if t.src and t.loader:
        geo = _load_geo(t, chem, canon)
    elif t.source_key:
        # Derived: fetch source asset geometry first
        src_key = t.source_key or ""
        src_asset = runtime_assets.get(src_key)
        if src_asset is None:
            raise KeyError(
                f"Target '{t.key}' source_key '{src_key}' not found in loaded assets"
            )
        if src_asset.mesh:
            geo = src_asset.mesh.raw
        elif src_asset.points:
            geo = src_asset.points.raw
        else:
            raise ValueError(
                f"Target '{t.key}': source asset '{src_key}' has no geometry loaded"
            )
    elif t.from_resource and t.selector:
        geo = t.selector.select(resource_registry[t.from_resource])
    else:
        raise ValueError(f"Target '{t.key}' has no src, source_key, or from_resource")

    # Apply reducer if present
    if t.reducer:
        reducer_fn = reducer_registry.get(t.reducer)
        if reducer_fn is None:
            raise KeyError(f"Unknown target reducer '{t.reducer}' for target '{t.key}'")

        rkwargs = dict(t.reducer_kwargs or {})
        # Cross-asset reducer support: a ``points_key`` in reducer_kwargs is
        # resolved to that asset's point geometry and passed as ``points=`` —
        # lets a reducer combine the source (e.g. a structure region) with a
        # second asset (e.g. the retro point cloud). Both must share a frame.
        pkey = rkwargs.pop("points_key", None)
        if pkey is not None:
            passet = runtime_assets.get(pkey)
            if passet is None or passet.points is None:
                raise KeyError(
                    f"Target '{t.key}' points_key '{pkey}' not found or has no points"
                )
            # ``points`` are in the SCENE frame (chem-shift applied at load) — what
            # the reducer averages. But an annotation/voxel membership lookup must
            # run in the annotation's NATIVE frame, so reload the source points raw
            # (no canonicalization, no chem-shift) and hand them over as
            # ``lookup_points``. See the frame invariant in
            # ``points_in_region_center_mass``. (Identity canon for the retro cloud
            # is guarded by ``DerivedTargetSpecModel.expand``.)
            rkwargs["points"] = passet.points.raw
            if passet.source_path is not None and passet.loader is not None:
                rkwargs["lookup_points"] = load_geometry(
                    Path(passet.source_path), loader=passet.loader
                )
        geo = reducer_fn(geo, **rkwargs)  # should return (3,) or (1,3)
        geo = np.asarray(geo, dtype=np.float64).reshape(1, 3)

    if isinstance(geo, trimesh.Trimesh):
        raise TypeError(f"Target '{t.key}' loader returned mesh; expected points")
    geo = np.asarray(geo, dtype=np.float64)
    if geo.ndim == 1:
        geo = geo.reshape(1, 3)

    spec = TargetSpec(
        **base_kwargs,
        source_path=Path(t.src) if t.src else None,
        loader=t.loader,
        source_key=t.source_key,
        reducer=t.reducer,
        reducer_kwargs=dict(t.reducer_kwargs),
        points=PointsTransformable(geo),
        approach_vector=np.array(t.approach_vector, float)
        if t.approach_vector
        else None,
        uncertainty_mm=t.uncertainty_mm,
    )
    return spec, geo


def load_resource(
    r: ResourceModel,
    chem: ChemShiftContext,
    canon: Optional[CanonicalizationRuntime] = None,
) -> GeometryOut:
    # Load the resource using the provided context and canonicalization
    geo = _load_geo(r, chem, canon)
    return geo


def build_rig(rig: ArcRigModel) -> ArcRig:
    return ArcRig(
        name=rig.name,
        ap_deg=JointRange(*rig.ap_deg),
        ml_deg=JointRange(*rig.ml_deg),
        min_arc_ap_sep_deg=rig.min_arc_ap_sep_deg,
        min_intra_arc_ml_sep_deg=rig.min_intra_arc_ml_sep_deg,
    )


def build_plan_state_from_config(
    cfg: ConfigModel,
    *,
    catalog: AssetCatalog | None = None,
    scene: Scene | None = None,
    target_index: dict[str, Float3] | None = None,
) -> PlanningState:
    """Build the ``PlanningState`` from ``cfg.plan`` alone — MESH-FREE.

    Only ``cfg.plan`` (arcs, calibrations, reticles, probe declarations) is
    needed for ``inline`` and ``catalog`` target kinds, so this is the cheap
    path for consumers that just read/write plan parameters (e.g. emitting plan
    YAMLs). ``node`` targets need geometry resolution: pass ``catalog`` + ``scene``
    from a full runtime build (``build_runtime_from_config`` does), otherwise a
    node target raises. ``target_index`` is populated in place for node targets.
    """
    if target_index is None:
        target_index = {}
    kinematics = Kinematics(
        arc_angles=dict(cfg.plan.arcs),
        rig=build_rig(cfg.plan.rig),
        subject_from_rig=build_subject_from_rig(cfg.plan.subject_from_rig),
    )
    calibrations = load_calibrations(cfg.plan.calibrations, cfg.plan.reticles)
    probes: dict[str, ProbePlan] = {}

    def resolve_ref(probe_name, ref):
        """``(target_key, target_point_LPS)`` for an inline, node or catalog ref.

        The config says RAS; the plan holds LPS.
        """
        if ref.kind == "inline":
            return None, tuple(
                convert_coordinate_system(
                    np.asarray(ref.point_RAS, float).reshape(1, 3), "RAS", "LPS"
                ).reshape(3)
            )
        if ref.kind == "node":
            if catalog is None or scene is None:
                raise ValueError(
                    f"Probe '{probe_name}' has a 'node' target "
                    f"('{ref.key}'), which needs geometry "
                    "resolution — build_plan_state_from_config requires a full "
                    "runtime (catalog + scene) for node targets."
                )
            transformed_points = resolve_base_geometry(catalog, scene, ref.key)
            if not transformed_points:
                raise RuntimeError(
                    f"Probe '{probe_name}' references unknown target '{ref.key}'"
                )
            target_index[ref.key] = transformed_points.raw
        return ref.key, None

    for probe_name, probe_decl in cfg.plan.probes.items():
        probe_calibrated = probe_name in calibrations
        if probe_calibrated:
            ap, ml = find_probe_angle(calibrations[probe_name].rotation)
        elif probe_decl.ap_local is not None:
            ap = probe_decl.ap_local
            ml = probe_decl.slider_ml
        elif probe_decl.arc is not None:
            ap = kinematics.get_arc(probe_decl.arc)
            ml = probe_decl.slider_ml
        else:
            ap = 0.0
            ml = probe_decl.slider_ml
        target_key, target_point_LPS = resolve_ref(probe_name, probe_decl.target)
        also_record = tuple(
            RegionRef(*resolve_ref(probe_name, ref)) for ref in probe_decl.also_record
        )
        probes[probe_name] = ProbePlan(
            kind=probe_decl.kind,
            arc_id=probe_decl.arc,
            bind_ap_to_arc=probe_decl.bind_ap_to_arc,
            ap_local=ap,
            ml_local=ml,
            ap_bias=probe_decl.ap_bias,
            ml_bias=probe_decl.ml_bias,
            spin=probe_decl.spin,
            past_target_mm=probe_decl.past_target_mm,
            offsets_LP=(-probe_decl.offsets_RA[0], -probe_decl.offsets_RA[1]),
            target_key=target_key,
            target_point_LPS=target_point_LPS,
            also_record=also_record,
            regions=tuple(probe_decl.regions),
            position_bearing_shank=(
                None
                if probe_decl.position_bearing_shank == "lowest"
                else probe_decl.position_bearing_shank
            ),
            calibrated=probe_decl.calibrated,
        )
    return PlanningState(
        kinematics=kinematics,
        probes=probes,
        calibrations=calibrations,
        target_index=target_index,
    )


def build_runtime_from_config(cfg: ConfigModel) -> RuntimeBundle:
    # 1) assets
    chem = ChemShiftContext.from_config(cfg)
    compiled_transforms = compile_all_transforms(cfg.transforms)
    runtime_assets: dict[str, AssetSpec] = {}
    for a in cfg.assets:
        maybe_cannon = _resolve_canon_model_to_runtime(a, cfg, compiled_transforms)
        base_kwargs = _base_spec_kwargs_from_model(a, cfg.materials)
        runtime_assets[a.key] = build_asset_spec(a, base_kwargs, chem, maybe_cannon)

    # 2) resources
    runtime_resources: dict[str, GeometryOut] = {}
    for r in cfg.resources:
        maybe_cannon = _resolve_canon_model_to_runtime(r, cfg, compiled_transforms)
        runtime_resources[r.key] = load_resource(r, chem, maybe_cannon)

    # 3) targets (specs + points index)
    runtime_targets: dict[str, TargetSpec] = {}
    target_index: dict[str, Float3] = {}
    skipped_targets: set[str] = set()
    for t in cfg.targets:
        maybe_cannon = _resolve_canon_model_to_runtime(t, cfg, compiled_transforms)
        base_kwargs = _base_spec_kwargs_from_model(t, cfg.materials)
        try:
            tspec, pts = build_target_spec(
                t,
                runtime_assets,
                base_kwargs,
                chem,
                maybe_cannon,
                _REDUCER_REGISTRY,
                resource_registry=runtime_resources,
            )
        except EmptyReductionError as exc:
            # A derived target whose reducer selected zero points has no
            # defined location — skip it (and any scene node that references
            # it) rather than aborting the whole build. Common for unused
            # contralateral targets in strictly ipsilateral retro subjects.
            logger.warning("Skipping target '%s': %s", t.key, exc)
            skipped_targets.add(t.key)
            continue
        runtime_targets[tspec.key] = tspec
        target_index[tspec.key] = pts

    catalog = AssetCatalog(assets=runtime_assets, targets=runtime_targets)

    # 4) scene
    scene = Scene()
    for n in cfg.scene.nodes:
        asset_key = n.asset
        if asset_key in skipped_targets:
            # Its target was dropped above (empty reduction) — drop the node.
            logger.warning(
                "Skipping scene node '%s': target '%s' was skipped",
                n.key,
                asset_key,
            )
            continue
        if asset_key not in runtime_assets and asset_key not in runtime_targets:
            raise KeyError(
                f"Scene node '{n.key}' references unknown asset '{asset_key}'"
            )

        node_tf = _resolve_scene_node_transform(n.transform, compiled_transforms)

        extras: dict[str, Any] = {}
        if n.pose_source_probe:
            extras["pose_source_probe"] = n.pose_source_probe

        scene.upsert(
            NodeInstance(
                key=n.key,
                asset_key=asset_key,
                transform=node_tf,
                tags=set(n.tags),
                material_override=None,
                enabled=True,
                extras=extras,
            )
        )

    # 5b) Resolve ALL target positions through scene transforms
    for key in list(runtime_targets):
        transformed = resolve_base_geometry(catalog, scene, key)
        if transformed is not None:
            target_index[key] = transformed.raw

    # 5) kinematics, calibrations, plans — shared mesh-free helper (node targets
    #    are resolved via the catalog + scene built above)
    plan_state = build_plan_state_from_config(
        cfg, catalog=catalog, scene=scene, target_index=target_index
    )

    return RuntimeBundle(
        asset_catalog=catalog,
        targets_pts=target_index,
        scene=scene,
        plan_state=plan_state,
    )
