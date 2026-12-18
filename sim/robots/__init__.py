"""Robot manifests and their import into a Newton model."""

import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from math import radians, tan
from os.path import relpath
from pathlib import Path
from tempfile import NamedTemporaryFile

import newton
import numpy as np
import warp as wp
from pxr import Usd, UsdGeom, UsdPhysics
from resolve_robotics_uri_py import resolve_robotics_uri

from sim.physics.usd import (
    CONVEX_CACHE,
    append_usd_builder,
    cached_usd_builder,
    editable_prim,
    expose_collision_meshes,
    import_asset,
    joint_index,
    model_builder,
    prim_name,
    reference_stage,
    usd_dependencies,
)
from sim.render.sensors import Camera
from sim.robots.collision import configure_collisions
from sim.robots.dynamics import controller_settings
from sim.robots.manifest import (
    ROBOT_MANIFEST,
    IKPosture,
    parse_ik_posture,
    read_robot_manifest,
)
from sim.utils import ASSETS, HAND_LINKS, REPO, get
from sim.utils.artifact_cache import cached_artifact, file_digest
from sim.utils.geometry import IDENTITY, transform

LINK_COVER_RADIUS = 0.02  # m, default largest sphere covering link surfaces in scene planning

HAND_HULL_LIMIT = 16  # parts per hand mesh: preserve pads within the validated contact budget.
PLANAR_JOINTS = ("base_x", "base_y", "base_yaw")
PLANAR_MAX_VEL = (1.0, 1.0, 1.5)


@contextmanager
def mjcf_import_source(source):
    """Resolve MJCF asset paths before Newton reads compiler settings one file at a time."""
    source = Path(source).resolve()
    base = source.parent
    seen, resources = set(), []
    root = _expand_mjcf(source, base, seen, resources)
    compilers = root.findall("compiler")
    if len(seen) == 1 and len(compilers) <= 1:
        settings = compilers[0].attrib if compilers else ()
        if "meshdir" not in settings or "texturedir" in settings or "assetdir" in settings:
            yield str(source)
            return

    _resolve_mjcf_resources(source, compilers, resources)
    with NamedTemporaryFile(suffix=".xml") as file:
        ET.ElementTree(root).write(file, encoding="utf-8")
        file.flush()
        yield file.name


def robot_source_files(source: Path):
    """Collect the URDF or MJCF source, includes, meshes and textures, or None for an incomplete model."""
    source = Path(source).resolve()
    base = source.parent
    if source.suffix == ".urdf":
        files = {source}
        for element in ET.parse(source).iter():
            if element.tag not in ("mesh", "texture") or not (filename := element.get("filename")):
                continue
            if filename.startswith(("package://", "model://", "file:")):
                roots = [str(base.parent.parent)] if filename.startswith("package://") else []
                try:
                    filename = resolve_robotics_uri(filename, package_dirs=roots)
                except FileNotFoundError:
                    # Let the importer report missing resources. Never cache a partial import.
                    return None
            files.add(base / filename)
        if not all(path.is_file() for path in files):
            return None
        return files

    seen, resources = set(), []
    root = _expand_mjcf(source, base, seen, resources)
    _resolve_mjcf_resources(source, root.findall("compiler"), resources)
    seen.update(Path(element.attrib[key]) for element, key, _ in resources)
    if not all(path.is_file() for path in seen):
        return None
    return seen


def _resolve_mjcf_resources(source, compilers, resources):
    base = source.parent
    # MuJoCo's XML reader looks for included resources using the last explicit
    # directory of each kind. Its compiler subsequently applies assetdir in order.
    declared = {key: value for compiler in compilers for key, value in compiler.attrib.items()}
    meshdir = texturedir = "."
    strip = False
    for compiler in compilers:
        # A later assetdir replaces *both* earlier directories. Specific settings
        # on the same compiler then override it, regardless of XML attribute order.
        assetdir = compiler.attrib.pop("assetdir", None)
        if assetdir is not None:
            meshdir = texturedir = assetdir
        meshdir = compiler.attrib.pop("meshdir", meshdir)
        texturedir = compiler.attrib.pop("texturedir", texturedir)
        if "strippath" in compiler.attrib:
            strip = compiler.attrib.pop("strippath") == "true"

    for element, key, author in resources:
        filename = element.attrib[key]
        lookup = "."
        if element.tag == "texture":
            directory = texturedir
            lookup = declared.get("texturedir") or declared.get("assetdir", ".")
        elif element.tag in ("mesh", "skin", "hfield", "flexcomp"):
            directory = meshdir
            lookup = declared.get("assetdir", ".")
            if element.tag == "mesh":
                lookup = declared.get("meshdir") or lookup
        else:
            directory = "."
        if author != source and not (base / lookup / filename).is_file():
            filename = str(author.parent / filename)
        if strip and element.tag in ("mesh", "skin", "hfield", "texture"):
            filename = Path(filename.replace("\\", "/")).name
        element.set(key, str(base / directory / filename))


def _expand_mjcf(source, base, seen, resources):
    """Paste includes in document order and retain the authoring directory of file references."""
    if source in seen:
        raise ValueError(f"MJCF includes the same file more than once: {source}")
    seen.add(source)
    root = ET.parse(source).getroot()
    resources.extend(
        (element, key, source)
        for element in root.iter()
        if element.tag != "include"
        for key, value in element.attrib.items()
        if value and (key == "file" or (element.tag == "texture" and key.startswith("file")))
    )
    for parent in list(root.iter()):
        for index in reversed(range(len(parent))):
            child = parent[index]
            if child.tag == "include":
                name = child.attrib["file"]
                path = base / name
                if not path.is_file():
                    path = source.parent / name
                included = _expand_mjcf(path.resolve(), base, seen, resources)
                if len(child) or not len(included):
                    raise ValueError(f"Invalid MJCF include in {source}: {name}")
                parent[index : index + 1] = list(included)
    return root


@dataclass(frozen=True)
class Part:
    """One controlled body part (arm, gripper, joints or base): an action/state slice with its drives."""

    name: str
    kind: str
    joints: tuple
    initial_qpos: tuple
    kp: tuple
    kd: tuple
    source: Path | None = None
    mount: tuple = IDENTITY
    parent: str | None = None
    eef: str = ""
    fingers: tuple = ()
    fingers_down: tuple = ()  # a reachable robot_base wxyz orientation with the fingers pointing down
    closed: tuple = ()
    open: tuple = ()
    effort: tuple = ()
    velocity: tuple = ()
    armature: float = 0.0
    friction: tuple = (1.0, 1.0)
    gravcomp: bool = True
    self_collisions: bool = False
    acceleration: float = 0.0  # planner joint limits: rad/s^2 (or m/s^2), rad/s^3
    jerk: float = 0.0
    contact_speed_fraction: float = 0.25  # fraction of each joint's rated speed for contact motions
    sphere_density: float = 1.0  # planner collision spheres per hull, relative to cuRobo's estimate
    sphere_buffer: float = 0.0  # m added to every planner sphere radius
    cover_radius: float = LINK_COVER_RADIUS  # m, a part may coarsen its scene cover spheres (e.g. a torso)
    ik_posture: IKPosture | None = None
    convex_hull_links: tuple[str, ...] = ()
    particle_box_sections: tuple = ()

    def build(self, builder, placed):
        """Configure this part's drives in the imported model; returns its model indices."""
        indices = [joint_index(builder, placed[2], n) for n in self.joints]
        dofs = tuple(builder.joint_qd_start[j] for j in indices)
        coords = tuple(builder.joint_q_start[j] for j in indices)
        fingers = self.fingers or (
            tuple(builder.body_label[builder.joint_child[j]].rsplit("/", 1)[-1] for j in indices)
            if self.kind == "gripper"
            else ()
        )
        for i, dof in enumerate(dofs):
            builder.joint_target_ke[dof], builder.joint_target_kd[dof] = self.kp[i], self.kd[i]
            builder.joint_effort_limit[dof] = self.effort[i]
            if self.velocity:
                builder.joint_velocity_limit[dof] = self.velocity[i]
            builder.joint_armature[dof] = self.armature
            builder.joint_target_mode[dof] = int(
                newton.JointTargetMode.VELOCITY if self.kind == "base" else newton.JointTargetMode.POSITION
            )
        targets = self.target(self.initial_qpos[0]) if self.kind == "gripper" else self.initial_qpos
        for coord, value in zip(coords, targets, strict=True):
            builder.joint_q[coord] = builder.joint_target_q[coord] = value
        return Binding(placed[1], coords, dofs, fingers)

    @property
    def action_dim(self):
        return 1 if self.kind == "gripper" else len(self.joints)

    def target(self, opening):
        return np.asarray(self.closed) + np.clip(opening, 0.0, 1.0) * (np.asarray(self.open) - self.closed)


def arm_builder(name, source, pose, visuals, collision_group, convex_hull_links=(), particle_box_sections=()):
    """One authored USD arm import; scenes copy it instead of re-parsing its convex decomposition.

    ``collision_group`` None keeps self-collisions; a negative group disables collisions among the arm's
    own shapes and keeps them against every other shape, as the importer's per-pair filter did.
    """

    def prepare(builder):
        stage = reference_stage(name, source, pose)
        expose_collision_meshes(stage)
        configure_arm_hulls(stage, stage.GetDefaultPrim(), convex_hull_links)
        import_asset(builder, name, stage, visuals=visuals, floating=False)
        if particle_box_sections:
            particle_contact_boxes(builder, particle_box_sections, stage.GetDefaultPrim())
        if collision_group is not None:
            collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
            builder.shape_collision_group[:] = [
                collision_group if flags & collide else group
                for flags, group in zip(builder.shape_flags, builder.shape_collision_group, strict=True)
            ]
            # The group already excludes every pair inside the arm, including its joint-parent filters.
            builder.shape_collision_filter_pairs = []

    return cached_usd_builder(
        "robot-arm",
        source,
        (name, pose, visuals, collision_group, convex_hull_links, particle_box_sections),
        prepare,
        files=(__file__,),
    )


def configure_arm_hulls(stage, root, convex_hull_links):
    if convex_hull_links:
        # Replace only the collision approximation on the specified rigid bodies.
        paths = []
        for mesh in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not mesh.IsA(UsdGeom.Mesh) or not mesh.HasAPI(UsdPhysics.CollisionAPI):
                continue
            body = mesh.GetParent()
            while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            if body and body.GetName() in convex_hull_links:
                paths.append(mesh.GetPath())
        for path in paths:
            UsdPhysics.MeshCollisionAPI.Apply(editable_prim(stage, path)).CreateApproximationAttr(
                "convexHull"
            )


def particle_contact_boxes(builder, sections, root):
    """Use the CAD cross-section bounds for soft contact, retaining the rigid finger colliders."""
    cache = UsdGeom.XformCache()
    cfg = newton.ModelBuilder.ShapeConfig(
        density=0.0, is_visible=False, has_shape_collision=False, has_particle_collision=True
    )
    for link, cuts in sections:
        body = next(
            p for p in Usd.PrimRange(root) if p.GetName() == link and p.HasAPI(UsdPhysics.RigidBodyAPI)
        )
        index = builder.body_label.index(str(body.GetPath()))
        samples = []
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            owner = prim.GetParent()
            while owner != body and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            if owner != body:
                continue
            mesh = UsdGeom.Mesh(prim)
            matrix = np.asarray(cache.ComputeRelativeTransform(prim, body)[0])
            points = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
            samples.append(points)
            # A clipped polygon's extrema occur at its vertices or where an edge crosses a cut.
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            ends = np.cumsum(mesh.GetFaceVertexCountsAttr().Get()) - 1
            following = np.roll(faces, -1)
            following[ends] = faces[np.r_[0, ends[:-1] + 1]]
            first, second = points[faces], points[following]
            for z in cuts:
                crosses = (first[:, 2] < z) != (second[:, 2] < z)
                a, delta = first[crosses], second[crosses] - first[crosses]
                boundary = a + delta * ((z - a[:, 2]) / delta[:, 2])[:, None]
                boundary[:, 2] = z
                samples.append(boundary)
        if not samples:
            raise ValueError(f"No collision mesh on finger {body.GetPath()}")
        points = np.concatenate(samples)
        if not points[:, 2].min() < cuts[0] <= cuts[-1] < points[:, 2].max():
            raise ValueError(f"Finger section depths are outside the CAD surface on {body.GetPath()}")
        particle = int(newton.ShapeFlags.COLLIDE_PARTICLES)
        for shape in builder.body_shapes[index]:
            if builder.shape_type[shape] in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
                builder.shape_flags[shape] &= ~particle
        for section, (lo, hi) in enumerate(zip((-np.inf, *cuts), (*cuts, np.inf), strict=True)):
            band = points[(points[:, 2] >= lo) & (points[:, 2] <= hi)]
            lower, upper = band.min(axis=0), band.max(axis=0)
            hx, hy, hz = (upper - lower) / 2
            builder.add_shape_box(
                index,
                xform=wp.transform((lower + upper) / 2, wp.quat_identity()),
                hx=hx,
                hy=hy,
                hz=hz,
                cfg=cfg,
                label=f"{body.GetPath()}/particle_box_{section}",
            )


class Binding:
    """Model indices of one part inside one Physics build; never part of the scene description."""

    def __init__(self, bodies, coordinates, dofs, fingers):
        self.bodies = bodies
        self.coordinates = coordinates
        self.dofs = dofs
        self.fingers = fingers


class Robot:
    """Robot description; scene overrides return a new instance and never mutate a loaded one."""

    def __init__(
        self,
        id,
        base,
        parts,
        cameras,
        visual_usd=None,
        source=None,
        base_kind="fixed",
        mobile=False,
        max_vel=(0.0, 0.0, 0.0),
        wheels=((), ()),
        assembly_usd=None,
        controller=None,
        self_collision_ignore=(),
        base_acceleration=None,
        package=None,
    ):
        self.id = id
        self.base = base
        self.parts = parts
        self.cameras = cameras
        self.visual_usd = visual_usd
        self.source = source
        self.base_kind = base_kind
        self.mobile = mobile
        self.max_vel = max_vel
        self.base_acceleration = base_acceleration
        self.wheels = wheels
        self.assembly_usd = assembly_usd
        self.controller = controller
        # Link name pairs the planner never checks against each other, e.g. a folded leg's touching links.
        self.self_collision_ignore = self_collision_ignore
        self.package = package

    def __eq__(self, other):
        return vars(self) == vars(other)

    def __hash__(self):
        return hash(tuple(vars(self).values()))

    @classmethod
    @lru_cache(maxsize=64)
    def load(cls, robot_id, base=None, *, mobile=False, package=None):
        configured_package = Path(package) if package is not None else None
        package = configured_package or ASSETS / "robots" / robot_id
        path = package / ROBOT_MANIFEST
        spec = read_robot_manifest(package)
        source = (package / spec["source"]).resolve()
        mounts = tuple((m["name"], tuple(m["pose"])) for m in spec.get("arm_mounts", ()))
        base_kind = spec["base"]["kind"]
        assembled = bool(mounts and base_kind == "mobile")
        if mobile and base_kind != "mobile":
            raise ValueError(f"{path}: the preset does not support a mobile base")
        max_vel = tuple(spec["base"].get("max_vel", PLANAR_MAX_VEL if assembled and mobile else (0.0,) * 3))
        contact, planner, parts, offset = spec.get("contact", {}), spec["planner"], [], 0
        for g in spec["parts"]:
            kind = g["kind"]
            if kind == "base" and not mobile:
                continue
            joints = tuple(g.get("joints", PLANAR_JOINTS if kind == "base" else ()))
            dim = 1 if kind == "gripper" else len(joints)
            initial = (0.0,) * dim if kind == "base" else tuple(spec["default_qpos"][offset : offset + dim])
            if kind != "base":
                offset += dim
            parent = g.get("mount") if kind == "gripper" else None
            parent = parent or (g["name"].replace("_gripper", "_arm") if kind == "gripper" else None)
            parts.append(
                Part(
                    name=g["name"],
                    kind=kind,
                    joints=joints,
                    initial_qpos=initial,
                    kp=tuple(g.get("kp", (0.0,) * len(joints))),
                    kd=tuple(g.get("kd", (0.0,) * len(joints))),
                    source=source if mounts and not assembled and kind == "arm" else None,
                    mount=get(mounts, g.get("mount"), IDENTITY) if kind == "arm" else IDENTITY,
                    parent=parent,
                    eef=g.get("eef", ""),
                    fingers=tuple(g.get("finger_links", ())),
                    fingers_down=tuple(g.get("fingers_down", ())),
                    closed=tuple(g.get("closed", ())),
                    open=tuple(g.get("open", ())),
                    effort=tuple(g.get("effort_limit", (0.0,) * len(joints))),
                    velocity=tuple(
                        g.get(
                            "velocity_limit",
                            max_vel if kind == "base" else (0.0,) * len(joints),
                        )
                    ),
                    armature=g.get("armature", 0.0),
                    friction=(contact.get("dynamic_friction", 1.0),) * 2,
                    gravcomp=bool(g.get("gravcomp", spec.get("gravcomp", 1.0))),
                    self_collisions=bool(contact.get("enabled_self_collisions", False)),
                    acceleration=planner["max_acceleration"],
                    jerk=planner["max_jerk"],
                    contact_speed_fraction=planner.get("contact_speed_fraction", Part.contact_speed_fraction),
                    sphere_density=planner["sphere_density"],
                    sphere_buffer=planner["sphere_buffer"],
                    cover_radius=g.get("cover_radius", LINK_COVER_RADIUS),
                    ik_posture=parse_ik_posture(g.get("ik_posture"), len(joints), path, g["name"]),
                )
            )
        if offset != len(spec["default_qpos"]):
            raise ValueError(f"default_qpos does not match YAML part order: {path}")
        if assembled and mobile and not any(part.kind == "base" for part in parts):
            parts.append(
                Part(
                    name="base",
                    kind="base",
                    joints=PLANAR_JOINTS,
                    initial_qpos=(0.0,) * 3,
                    kp=(0.0,) * 3,
                    kd=(10000.0,) * 3,
                    effort=(20000.0,) * 3,
                    velocity=max_vel,
                )
            )
        cameras = tuple(
            Camera(
                c["name"],
                c["name"],
                c.get("mount", "robot" if not mounts else None),
                c["link"] if c["link"] != "world" else None,
                tuple(c["offset"]),
                c.get("focal_length", 20.955 / (2 * tan(radians(c["hfov"]) / 2))),
                c.get("horizontal_aperture", 20.955),
                tuple(c.get("clipping_range", (0.01, 20.0))),
                tuple(c.get("resolution", (640, 480))),
                0.0,
                0.0,
            )
            for c in spec["cameras"]
        )
        return cls(
            robot_id,
            tuple(base if base is not None else spec["base"].get("pose", IDENTITY)),
            tuple(parts),
            cameras,
            visual_usd=(package / spec["visual_usd"]).resolve() if "visual_usd" in spec else None,
            source=source if not mounts else None,
            assembly_usd=source if assembled else None,
            controller=controller_settings(spec.get("controller", {})),
            self_collision_ignore=tuple(tuple(pair) for pair in planner.get("self_collision_ignore", ())),
            base_kind=base_kind,
            mobile=mobile,
            max_vel=max_vel,
            base_acceleration=spec["base"].get("max_acceleration"),
            wheels=tuple(tuple(spec.get("wheels", {}).get(k, ())) for k in ("steer", "drive")),
            package=configured_package,
        )

    def replace(self, **changes):
        return Robot(**{**vars(self), **changes})

    def build(self, builder, visuals=False, *, cloth_contacts=False):
        """Import the robot into a Newton builder; returns each part's model indices by name."""
        preset = (
            Robot.load(self.id, mobile=self.mobile, package=self.package).parts if len(self.parts) > 1 else ()
        )
        if self.assembly_usd:
            arms = tuple(
                (
                    part.name,
                    part.parent,
                    part.convex_hull_links,
                    part.friction[1],
                    part.gravcomp,
                    part.particle_box_sections if cloth_contacts else (),
                )
                for part in self.parts
                if part.kind == "arm"
            )
            gravity = builder.gravity
            imported = cached_usd_builder(
                "robot-assembly",
                self.assembly_usd,
                (
                    self.base,
                    self.mobile,
                    arms,
                    visuals,
                    tuple(gravity),
                    self.wheels if self.mobile else (),
                    tuple(
                        (p.name, p.kind, p.parent, p.joints, p.initial_qpos, p.fingers, p.closed, p.open)
                        for p in preset
                    ),
                ),
                lambda rig: self._prepare_assembly(rig, arms, visuals, gravity, preset),
                files=(__file__, Path(__file__).with_name("collision.py")),
            )
            first_body, first_joint = builder.body_count, builder.joint_count
            append_usd_builder(builder, imported)
            bodies = range(first_body, builder.body_count)
            joints = range(first_joint, builder.joint_count)
            bindings = {}
            for part in self.parts:
                scope = "/rig/" + (part.parent or part.name) + "/"
                links = tuple(i for i in bodies if builder.body_label[i].startswith(scope))
                axes = tuple(i for i in joints if builder.joint_label[i].startswith(scope))
                bindings[part.name] = part.build(builder, (part.name, links, axes, ()))
            chassis = tuple(i for i in bodies if builder.body_label[i].startswith("/rig/chassis/"))
            bindings["chassis"] = Binding(chassis, (), (), ())
            return bindings
        if self.source and not any(part.source for part in self.parts):
            first_body, first_joint, first_shape = (
                builder.body_count,
                builder.joint_count,
                builder.shape_count,
            )
            imported = self._cached_source_builder(visuals, preset)
            append_usd_builder(builder, imported)
            joints = tuple(range(first_joint, builder.joint_count))
            shapes = tuple(range(first_shape, builder.shape_count))
            if self.mobile:
                yaw = joint_index(builder, joints, "base_yaw")
                bodies = tuple(range(builder.joint_child[yaw], builder.body_count))
                pose = transform(self.base)
                if self.source.suffix == ".urdf":
                    builder.joint_X_p[yaw] = wp.transform(pose.p, wp.quat_identity())
                    builder.joint_X_c[yaw] = wp.transform((0.0, 0.0, 0.0), wp.quat_inverse(pose.q))
                else:
                    # MJCF stores world-space link poses and may offset the root joint.
                    builder.joint_X_p[yaw] = pose * builder.joint_X_p[yaw]
                    for body in bodies:
                        builder.body_q[body] = pose * builder.body_q[body]
            else:
                bodies = tuple(range(first_body, builder.body_count))
            placed = ("robot", bodies, joints, shapes)
            return {part.name: part.build(builder, placed) for part in self.parts}
        first_body = builder.body_count
        placed = self._import(builder, visuals=visuals) if self.source else (self.id, (), (), ())
        bindings = {}
        for part in self.parts:
            if part.source:
                placed = self._import(builder, part, visuals, cloth_contacts=cloth_contacts)
                for sh in range(placed[3][0], builder.shape_count):
                    builder.shape_material_mu[sh] = part.friction[1]
            bindings[part.name] = part.build(builder, placed)
        if preset:
            self._configure_collisions(builder, range(first_body, builder.body_count), preset)
        return bindings

    def _cached_source_builder(self, visuals, preset):
        """Cache URDF/MJCF robot import, convex hulls and self-collision filters by asset content."""
        base = IDENTITY if self.mobile else self.base
        visual_deps = ()
        if visuals and self.visual_usd:
            files, unresolved = usd_dependencies(self.visual_usd)
            visual_deps = (
                tuple((relpath(path, self.visual_usd.parent), digest) for path, digest in files),
                unresolved,
            )
        dependencies = _source_dependencies(self.source)
        inputs = (
            dependencies,
            visual_deps,
            base,
            self.mobile,
            len(self.parts) > 1,
            self.wheels,
            self.parts[0].friction[1],
            visuals,
            tuple(
                (p.name, p.kind, p.parent, p.joints, p.initial_qpos, p.fingers, p.closed, p.open)
                for p in preset
            ),
        )

        def prepare():
            sub = model_builder()
            self.replace(base=base)._import(sub, visuals=visuals)
            if preset:
                self._configure_collisions(sub, range(sub.body_count), preset)
            sub.prepare_convex_support()
            return sub

        if dependencies is None:
            return prepare()
        return cached_artifact(
            "robot-source",
            inputs,
            prepare,
            files=(
                __file__,
                Path(__file__).with_name("collision.py"),
                REPO / "sim/physics/usd.py",
                REPO / "tools/installation/engine.patch",
            ),
            packages=("newton", "warp-lang", "mujoco", "coacd", "numpy", "scipy", "trimesh", "usd-core"),
        )

    def _prepare_assembly(self, builder, arms, visuals, gravity, preset):
        builder.gravity = gravity
        stage = reference_stage("rig", self.assembly_usd, self.base)
        expose_collision_meshes(stage)
        for name, _, hulls, _, _, _ in arms:
            configure_arm_hulls(stage, stage.GetPrimAtPath("/rig/" + name), hulls)
        parent, _ = (
            _planar_slides(builder, "/rig/base", joint_prefix="/rig/base/") if self.mobile else (-1, ())
        )
        _, _, joints, _ = import_asset(
            builder,
            "rig",
            stage,
            visuals=visuals,
            floating=None if self.mobile else False,
            parent_body=parent,
            base_joint=_planar_yaw("/rig/base/base_yaw") if self.mobile else None,
            enable_self_collisions=bool(preset),
        )
        if self.mobile:
            yaw = joint_index(builder, joints, "base_yaw")
            # The chassis origin is offset from robot_base. Pivot about robot_base in world Z.
            pivot = wp.transform(self.base[:3], wp.quat_identity())
            chassis = builder.body_q[builder.joint_child[yaw]]
            builder.joint_X_p[yaw] = pivot
            builder.joint_X_c[yaw] = wp.transform_multiply(wp.transform_inverse(chassis), pivot)
            for names in self.wheels:
                for name in names:
                    joint = joint_index(builder, joints, name)
                    dof = builder.joint_qd_start[joint]
                    builder.joint_target_ke[dof] = builder.joint_target_kd[dof] = 0.0
                    builder.joint_target_mode[dof] = int(newton.JointTargetMode.NONE)
                    for shape in builder.body_shapes[builder.joint_child[joint]]:
                        builder.shape_flags[shape] &= ~int(
                            newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.COLLIDE_PARTICLES
                        )
        for name, parent, _, friction, gravcomp, sections in arms:
            scope = "/rig/" + (parent or name) + "/"
            for body, label in enumerate(builder.body_label):
                if label.startswith(scope):
                    if gravcomp:
                        builder.custom_attributes["mujoco:gravcomp"].values[body] = 1.0
                    for shape in builder.body_shapes[body]:
                        builder.shape_material_mu[shape] = friction
            if sections:
                particle_contact_boxes(builder, sections, stage.GetPrimAtPath(scope.rstrip("/")))
        if preset:
            self._configure_collisions(builder, range(builder.body_count), preset)

    def collision_inputs(self, builder, bodies, preset):
        """Resolve preset coordinates and independent gripper branches used in collision measurement."""
        body_set = set(bodies)
        robot_joints = tuple(j for j, body in enumerate(builder.joint_child) if body in body_set)
        default = np.asarray(builder.joint_q).copy()
        protected = set()
        closing = []
        for part in preset:
            joints = robot_joints
            if self.assembly_usd:
                scope = f"/rig/{part.parent or part.name}/"
                joints = tuple(j for j in joints if builder.joint_label[j].startswith(scope))
            elif part.source:
                scope = f"/{part.name}/"
                joints = tuple(j for j in joints if builder.joint_label[j].startswith(scope))
            indices = tuple(joint_index(builder, joints, name) for name in part.joints)
            coords = [builder.joint_q_start[j] for j in indices]
            default[coords] = (
                part.target(part.initial_qpos[0]) if part.kind == "gripper" else part.initial_qpos
            )
            if part.kind == "gripper":
                closing.append((coords, part.target(0.0)))
                if part.fingers:
                    fingers = tuple(
                        b
                        for b in bodies
                        if builder.body_label[b].rsplit("/", 1)[-1] in part.fingers
                        and (not self.assembly_usd or builder.body_label[b].startswith(scope))
                    )
                    protected.update(combinations(fingers, 2))
                    continue
                branches = np.full(builder.body_count, -1, dtype=int)
                for branch, joint in enumerate(indices):
                    branches[builder.joint_child[joint]] = branch
                for j in robot_joints:
                    parent, child = builder.joint_parent[j], builder.joint_child[j]
                    if parent >= 0 and branches[child] == -1:
                        branches[child] = branches[parent]
                fingers = [b for b in bodies if branches[b] >= 0]
                protected.update((a, b) for a, b in combinations(fingers, 2) if branches[a] != branches[b])
        closed = default.copy()
        for coords, target in closing:
            closed[coords] = target
        return protected, default, closed

    def _configure_collisions(self, builder, bodies, preset):
        protected, default, closed = self.collision_inputs(builder, bodies, preset)
        return configure_collisions(builder, bodies, protected, default, closed)

    def _import(self, builder, part=None, visuals=False, *, cloth_contacts=False):
        """Import mounted USD arms or a whole URDF/MJCF; keep visual wheel geometry."""
        authored = part is not None and part.source.suffix.lower() in (".usd", ".usda", ".usdc")
        if part is not None:
            pose = wp.transform_multiply(transform(self.base), transform(part.mount))
            b, j, sh = builder.body_count, builder.joint_count, builder.shape_count
            # A negative group per arm replaces the importer's all-pairs self-collision filter.
            group = None if part.self_collisions or len(self.parts) > 1 else -1 - self.parts.index(part)
            builder.add_builder(
                arm_builder(
                    part.name,
                    part.source,
                    (*map(float, (*pose.p, *pose.q)),),
                    visuals,
                    group,
                    part.convex_hull_links,
                    part.particle_box_sections if cloth_contacts else (),
                )
            )
            # Newton filters world-fixed links against static shapes already present at import (the ground);
            # the arm was imported into an empty builder, so apply that joint-parent filter here.
            collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
            statics = [s for s in builder.body_shapes[-1] if s < sh and builder.shape_flags[s] & collide]
            for joint in range(j, builder.joint_count):
                if builder.joint_parent[joint] == -1 and builder.joint_collision_filter_parent[joint]:
                    for shape in builder.body_shapes[builder.joint_child[joint]]:
                        if builder.shape_flags[shape] & collide:
                            for static in statics:
                                builder.add_shape_collision_filter_pair(static, shape)
            placed = (
                part.name,
                tuple(range(b, builder.body_count)),
                tuple(range(j, builder.joint_count)),
                tuple(range(sh, builder.shape_count)),
            )
        else:
            parent, base_joints = _planar_slides(builder, "/robot") if self.mobile else (-1, ())
            b, j, sh = builder.body_count, builder.joint_count, builder.shape_count
            # Newton importer configuration boundary: yaw connects directly to the source base body.
            base_joint = _planar_yaw("base_yaw") if self.mobile else None
            if self.source.suffix == ".urdf":
                first_dof = len(builder.joint_effort_limit)
                builder.add_urdf(
                    str(self.source),
                    xform=transform(self.base),
                    floating=False if base_joint is None else None,
                    base_joint=base_joint,
                    parent_body=parent,
                    enable_self_collisions=len(self.parts) > 1,
                )
                # A zero URDF effort denotes an unpowered axis. MuJoCo rejects
                # a [0, 0] actuator force range even on joints without an actuator.
                for dof in range(first_dof, len(builder.joint_effort_limit)):
                    if builder.joint_effort_limit[dof] == 0:
                        builder.joint_target_mode[dof] = int(newton.JointTargetMode.NONE)
                        builder.joint_effort_limit[dof] = newton.MAXVAL
            else:
                with mjcf_import_source(self.source) as source:
                    builder.add_mjcf(
                        source,
                        xform=transform(self.base),
                        floating=False if base_joint is None else None,
                        base_joint=base_joint,
                        parent_body=parent,
                        enable_self_collisions=len(self.parts) > 1,
                        parse_mujoco_options=False,
                        ignore_names=("floor",),
                        override_root_xform=True,
                    )
            # Import labels are not USD paths; use one flat body scope consistently for rendering.
            for body in range(b, builder.body_count):
                builder.body_label[body] = f"/robot/{prim_name(builder.body_label[body].rsplit('/', 1)[-1])}"
            placed = (
                "robot",
                tuple(range(b, builder.body_count)),
                tuple(base_joints) + tuple(range(j, builder.joint_count)),
                tuple(range(sh, builder.shape_count)),
            )
            wheel_bodies = tuple(
                builder.joint_child[joint_index(builder, placed[2], n)]
                for names in self.wheels
                for n in names
            )
            for names in self.wheels:
                for name in names:
                    joint = joint_index(builder, placed[2], name)
                    dof = builder.joint_qd_start[joint]
                    # Hold collision-free wheels at rest; displayed angles have independent FK.
                    # URDF exports zero effort/velocity and equal limits, invalid for MuJoCo.
                    builder.joint_limit_lower[dof], builder.joint_limit_upper[dof] = -1e6, 1e6
                    builder.joint_effort_limit[dof] = builder.joint_velocity_limit[dof] = 1e6
                    builder.joint_target_ke[dof], builder.joint_target_kd[dof] = 1000.0, 20.0
                    builder.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
            for shape in placed[3]:
                builder.shape_material_mu[shape] = self.parts[0].friction[1]
                if builder.shape_body[shape] in wheel_bodies:
                    builder.shape_flags[shape] &= ~int(
                        newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.COLLIDE_PARTICLES
                    )
        _, bodies, _, shapes = placed
        hand = tuple(b for b in bodies if builder.body_label[b].rsplit("/", 1)[-1] in HAND_LINKS)
        if not authored:
            meshes = [
                sh
                for sh in shapes
                if builder.shape_type[sh] == newton.GeoType.MESH
                and builder.shape_flags[sh] & int(newton.ShapeFlags.COLLIDE_SHAPES)
            ]
            if visuals and self.source and self.visual_usd:
                # The exterior has one body-local scope per URDF/MJCF link.
                # Newton splits material subsets for the interactive viewer.
                exterior = newton.ModelBuilder()
                exterior.add_usd(str(self.visual_usd))
                display = newton.ModelBuilder.ShapeConfig(
                    density=0.0, has_shape_collision=False, has_particle_collision=False
                )
                for sh in shapes:
                    builder.shape_flags[sh] &= ~int(newton.ShapeFlags.VISIBLE)
                for sh, label in enumerate(exterior.shape_label):
                    link = label.split("/")[2]
                    body = builder.body_label.index(f"/robot/{link}", bodies[0], bodies[-1] + 1)
                    builder.add_shape_mesh(
                        body,
                        mesh=exterior.shape_source[sh],
                        xform=exterior.shape_transform[sh],
                        scale=exterior.shape_scale[sh],
                        color=exterior.shape_color[sh],
                        cfg=display,
                        label=label,
                    )
            elif visuals:
                # Collision approximations are not render geometry: keep each source mesh as a display-only
                # copy (no collision, no mass) and draw that instead of the hull.
                display = newton.ModelBuilder.ShapeConfig(
                    density=0.0, has_shape_collision=False, has_particle_collision=False, is_visible=True
                )
                for sh in meshes:
                    if not builder.shape_flags[sh] & int(newton.ShapeFlags.VISIBLE):
                        continue
                    builder.add_shape_mesh(
                        builder.shape_body[sh],
                        xform=builder.shape_transform[sh],
                        mesh=builder.shape_source[sh],
                        scale=builder.shape_scale[sh],
                        cfg=display,
                        color=builder.shape_color[sh],
                    )
                    builder.shape_flags[sh] &= ~int(newton.ShapeFlags.VISIBLE)
            for method, indices in (
                ("convex_hull", [sh for sh in meshes if builder.shape_body[sh] not in hand]),
                ("coacd", [sh for sh in meshes if builder.shape_body[sh] in hand]),
            ):
                if indices:
                    # Backend configuration boundary: preserve the uncapped object cache recipe.
                    builder.approximate_meshes(
                        method,
                        shape_indices=indices,
                        cache_dir=CONVEX_CACHE,
                        **({"max_convex_hull": HAND_HULL_LIMIT, "merge": True} if method == "coacd" else {}),
                    )
        gravcomp = builder.custom_attributes.get("mujoco:gravcomp")
        if (part is None or part.gravcomp) and gravcomp is not None:
            # Newton custom attributes are an indexed serialization boundary.
            gravcomp.values = {**(gravcomp.values or {}), **dict.fromkeys(bodies, 1.0)}
        return placed

    @property
    def arms(self):
        return tuple(part for part in self.parts if part.kind == "arm")

    @property
    def action_dim(self):
        return sum(g.action_dim for g in self.parts)

    @property
    def planar_base(self):
        return next((part for part in self.parts if part.kind == "base"), None)

    @property
    def mobile_control(self):
        return self.planar_base is not None or bool(self.drive_wheels)

    @property
    def drive_wheels(self):
        """Directly driven wheel joints on a mobile chassis without planar axes."""
        steer, drive = self.wheels
        return drive if self.mobile and not steer and self.planar_base is None else ()

    def with_camera_offsets(self, overrides):
        """Apply authored camera calibration in the preset's mounting frames."""
        if not overrides:
            return self
        unknown = overrides.keys() - {camera.name for camera in self.cameras}
        if unknown:
            raise ValueError(f"{self.id}: camera calibration names unknown cameras {sorted(unknown)}")
        cameras = []
        for camera in self.cameras:
            offset = overrides.get(camera.name)
            if offset:
                position = offset.get("offset_pos", camera.offset[:3])
                rotation = offset.get("offset_rot", camera.offset[3:])
                camera = replace(camera, offset=(*position, *rotation))
            cameras.append(camera)
        return self.replace(cameras=tuple(cameras))


def _planar_slides(builder, scope, *, joint_prefix=""):
    parent, joints = -1, []
    for name, axis in zip(PLANAR_JOINTS[:2], (newton.Axis.X, newton.Axis.Y), strict=True):
        body = builder.add_link(mass=0.001, inertia=wp.diag(wp.vec3(0.001)), label=f"{scope}/{name}")
        joints.append(builder.add_joint_prismatic(parent, body, axis=axis, label=joint_prefix + name))
        parent = body
    builder.add_articulation(joints)
    return parent, tuple(joints)


def _planar_yaw(label):
    return {
        "joint_type": newton.JointType.REVOLUTE,
        "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z)],
        "label": label,
    }


def _source_dependencies(source: Path):
    """Fingerprint the complete model for the builder cache."""
    source = Path(source).resolve()
    files = robot_source_files(source)
    if files is None:
        return None
    return (
        source.suffix,
        file_digest(source),
        tuple(sorted((relpath(p, source.parent), file_digest(p)) for p in files)),
    )
