"""Object assets registered from packaged USD content."""

# Asset registration rule: keep each ObjectAsset(...) entry on one physical line regardless of length; add new registrations the same way.
# ruff: noqa: E501

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import eva_sim.content.object_behaviors as object_behaviors

OBJECT_ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "objects"
AGENT_PRIMITIVE_DIR = OBJECT_ASSET_DIR / "agent_primitive"
ISAACLAB_OFFICIAL_DIR = OBJECT_ASSET_DIR / "IsaacLab_official"
IMAGE2ASSETS_DIR = OBJECT_ASSET_DIR / "image2assets"
AGENT_CAD_DIR = OBJECT_ASSET_DIR / "agent_cad"
AGENT_BLENDER_DIR = OBJECT_ASSET_DIR / "agent_blender"
SIMREADY_DIR = OBJECT_ASSET_DIR / "simready"

ASSET_ID_PATTERN = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*\Z")
AssetLoadType = Literal["rigid", "articulation", "deformable"]


@dataclass(frozen=True)
class ArticulationJointProperties:
    """Passive physics properties for one group of articulation joints.

    Args:
        name: Unique group name within the asset.
        joint_names: Exact articulation joint names covered by the group.
        static_friction: Static joint friction applied by PhysX.
        dynamic_friction: Dynamic joint friction applied by PhysX.
        viscous_friction: Velocity-proportional joint friction applied by PhysX.
        stiffness: Joint spring stiffness; zero preserves passive behavior.
        damping: Joint drive damping.
        effort_limit_sim: Optional positive drive force/torque limit.
        target_position: Spring rest position in meters or radians, independent of initial pose.
    """

    name: str
    joint_names: tuple[str, ...]
    static_friction: float = 0.1
    dynamic_friction: float = 0.1
    viscous_friction: float = 0.1
    stiffness: float = 0.0
    damping: float = 0.0
    effort_limit_sim: float | None = None
    target_position: float = 0.0


@dataclass(frozen=True)
class CompliantContactMaterial:
    """Physics material for an asset that needs compliant contact."""

    static_friction: float
    dynamic_friction: float
    restitution: float
    stiffness: float
    damping: float


@dataclass(frozen=True)
class ObjectAsset:
    """One registered scene asset.

    Args:
        asset_id: Stable object identifier used by task scenes.
        usd_path: Absolute path to the packaged physics USD.
        load_type: Isaac Lab scene entity type used to load the USD.
        articulation_root_prim_path: Root path relative to the spawned USD prim.
        scale: Optional USD instance scale.
        mass: Optional mass override in kilograms.
        disable_gravity: Optional gravity override for the asset's rigid bodies.
        contact_offset: Optional collision contact offset in meters.
        rest_offset: Optional collision rest offset in meters.
        compliant_contact_material: Optional compliant physics material for the asset.
        linear_damping: Optional linear damping in 1/s for the asset's rigid bodies.
        angular_damping: Optional angular damping in 1/s for the asset's rigid bodies.
        sleep_threshold: Optional mass-normalized kinetic energy threshold below which a
            rigid body may sleep; None keeps the simulator default.
        solver_position_iteration_count: Optional position iteration count for the asset's
            rigid bodies; None keeps the shared default.
        solver_velocity_iteration_count: Optional velocity iteration count for the asset's
            rigid bodies; None keeps the shared default.
        max_linear_velocity: Velocity limit in m/s for non-articulated rigid objects.
        max_angular_velocity: Velocity limit in degrees/s for non-articulated rigid objects.
        max_depenetration_velocity: Penetration correction limit in m/s for rigid objects.
        max_contact_impulse: Optional per-contact impulse limit in N s for rigid objects.
        joint_pos: Named initial joint positions for articulations.
        joint_properties: Friction and optional spring-drive properties for articulation joints.
        update_fn: Optional function deriving this object's authored state from the scene.
        state_factory: Optional (scene, entity_name, params, layout_index) factory creating
            entity.eva_state per instance/reset.
        sensor_requirements: Optional (entity_name, params) contact-sensor declaration.
    """

    asset_id: str
    usd_path: Path
    load_type: AssetLoadType = "rigid"
    articulation_root_prim_path: str | None = None
    scale: tuple[float, float, float] | None = None
    mass: float | None = None
    disable_gravity: bool | None = None
    contact_offset: float | None = None
    rest_offset: float | None = None
    compliant_contact_material: CompliantContactMaterial | None = None
    linear_damping: float | None = None
    angular_damping: float | None = None
    sleep_threshold: float | None = None
    solver_position_iteration_count: int | None = None
    solver_velocity_iteration_count: int | None = None
    max_linear_velocity: float = 1000.0
    max_angular_velocity: float = 1000.0
    max_depenetration_velocity: float = 5.0
    max_contact_impulse: float | None = None
    joint_pos: tuple[tuple[str, float], ...] = ()
    joint_properties: tuple[ArticulationJointProperties, ...] = ()
    update_fn: Callable | None = None
    state_factory: Callable | None = None
    sensor_requirements: Callable | None = None


# fmt: off
_REGISTERED_OBJECTS = (
    ObjectAsset("m3536_l3_waisted_cup", AGENT_BLENDER_DIR / "m3536_l3_waisted_cup/asset.usd"),
    ObjectAsset("m3536_l4_stackable_penholder", AGENT_BLENDER_DIR / "m3536_l4_stackable_penholder/asset.usd"),
    ObjectAsset("m2324_l2_apple", OBJECT_ASSET_DIR / "agent_blender/m2324_l2_apple/asset.usd"),
    ObjectAsset("m2324_l2_black_marker", OBJECT_ASSET_DIR / "agent_blender/m2324_l2_black_marker/asset.usd"),
    ObjectAsset("m2324_l2_blue_marker", OBJECT_ASSET_DIR / "agent_blender/m2324_l2_blue_marker/asset.usd"),
    ObjectAsset("m2324_l2_red_marker", OBJECT_ASSET_DIR / "agent_blender/m2324_l2_red_marker/asset.usd"),
    ObjectAsset("m2324_l2_round_holder", OBJECT_ASSET_DIR / "agent_blender/m2324_l2_round_holder/asset.usd"),
    ObjectAsset("m2324_l3_rect_holder", OBJECT_ASSET_DIR / "agent_blender/m2324_l3_rect_holder/asset.usd"),
    ObjectAsset("m2324_l3_wide_black_marker", OBJECT_ASSET_DIR / "agent_blender/m2324_l3_wide_black_marker/asset.usd"),
    ObjectAsset("m2324_l3_wide_blue_marker", OBJECT_ASSET_DIR / "agent_blender/m2324_l3_wide_blue_marker/asset.usd"),
    ObjectAsset("m2324_l3_wide_red_marker", OBJECT_ASSET_DIR / "agent_blender/m2324_l3_wide_red_marker/asset.usd"),
    ObjectAsset("m2324_l4_azure_pencil", OBJECT_ASSET_DIR / "agent_blender/m2324_l4_azure_pencil/asset.usd"),
    ObjectAsset("m2324_l4_black_pencil", OBJECT_ASSET_DIR / "agent_blender/m2324_l4_black_pencil/asset.usd"),
    ObjectAsset("m2324_l4_brown_pencil", OBJECT_ASSET_DIR / "agent_blender/m2324_l4_brown_pencil/asset.usd"),
    ObjectAsset("m2324_l4_wooden_cup", OBJECT_ASSET_DIR / "agent_blender/m2324_l4_wooden_cup/asset.usd"),
    ObjectAsset("m343738_oval_stacking_bowl", OBJECT_ASSET_DIR / "agent_blender/m343738_oval_stacking_bowl/asset.usd"),
    ObjectAsset("m3536_l2_palatial_small_cup", OBJECT_ASSET_DIR / "task_variants/m023_m038_layout_fix/m3536_l2_palatial_small_cup/asset.usd"),
    ObjectAsset("v181full_l2_tabletop_drawer_cabinet_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m066_m075_layout_20261108/v181full_l2_tabletop_drawer_cabinet_mdl_r1/package/sm_equipment_rolling_tool_cabinet_a01_01.usd", scale=(0.34, 0.34, 0.34), load_type="articulation", articulation_root_prim_path="/Geometry/body_01_obj_00"),
    ObjectAsset("v181full_l2_plastic_fork", OBJECT_ASSET_DIR / "task_variants/m066_m075_layout_20261108/v181full_l2_plastic_fork/package/asset.usd"),
    ObjectAsset("v181full_l3_storage_cabinet_catalog3171_root_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m066_m075_layout_20261108/v181full_l3_storage_cabinet_catalog3171_root_mdl_r1/package/sm_safety_firstAidCabinet_wallMounted_a01_01.usd", scale=(0.8, 0.8, 0.8), load_type="articulation", articulation_root_prim_path="/Geometry/body_01_obj_00"),
    ObjectAsset("v181full_l1_pink_spoon_655891f8b5_natural_r2", OBJECT_ASSET_DIR / "task_variants/m066_m075_layout_20261108/v181full_l1_pink_spoon_655891f8b5_natural_r2/package/pink_spoon.usda"),
    ObjectAsset("v181full_l4_toaster_with_crumb_tray", OBJECT_ASSET_DIR / "task_variants/m066_m075_layout_20261108/v181full_l4_toaster_with_crumb_tray/package/IsaacSim_asset_D00866.usd", load_type="articulation", articulation_root_prim_path="/part_00"),
    ObjectAsset("v181full_l2_cracker_carton_mdl_hull_r2", OBJECT_ASSET_DIR / "task_variants/shelf_repair_20261108/v181full_l2_cracker_carton_mdl_hull_r2/package/sm_food_box_cracker_a01_01.usda", scale=(0.75, 0.75, 0.75)),
    ObjectAsset("v181full_l2_food_carton", OBJECT_ASSET_DIR / "task_variants/shelf_repair_20261108/v181full_l2_food_carton/package/sm_food_processed_boxedFood_a01_01.usd", scale=(1.0, 1.0, 1.0), load_type="articulation", articulation_root_prim_path="/Geometry/sm_food_processed_boxedFood_a01_body_obj_00"),
    ObjectAsset("v181full_l2_medicine_carton_mdl_r1", OBJECT_ASSET_DIR / "task_variants/shelf_repair_20261108/v181full_l2_medicine_carton_mdl_r1/package/sm_medicine_a03_01.usd", scale=(1.0, 1.0, 1.0)),
    ObjectAsset("v181full_l2_shelf_retrieval_tray", OBJECT_ASSET_DIR / "task_variants/shelf_repair_20261108/v181full_l2_shelf_retrieval_tray/package/asset.usd", scale=(1.0, 1.0, 1.0)),
    ObjectAsset("v181full_l3_snack_catalog2137", OBJECT_ASSET_DIR / "task_variants/shelf_repair_20261108/v181full_l3_snack_catalog2137/package/asset.usd", scale=(0.8, 0.8, 0.8)),
    ObjectAsset("v181full_l3_medicine_catalog2857_mdl_r1", OBJECT_ASSET_DIR / "task_variants/shelf_repair_20261108/v181full_l3_medicine_catalog2857_mdl_r1/package/sm_medicine_b01_01.usd", scale=(0.8, 0.8, 0.8)),
    ObjectAsset("v181full_l3_basket_catalog6", OBJECT_ASSET_DIR / "task_variants/shelf_repair_20261108/v181full_l3_basket_catalog6/package/D00006.usd", scale=(0.75, 0.75, 0.75)),
    ObjectAsset("shelf_basic_b01_three_tier_repaired", OBJECT_ASSET_DIR / "task_variants/shelf_repair_20261108/storage_shelf/sm_storage_shelf_basic_b01_01.usd", contact_offset=0.001, rest_offset=0.0),
    ObjectAsset("v181_m5758_l5_banana_stand", OBJECT_ASSET_DIR / "agent_blender/m5758_banana_stand_l5_20261108/asset.usd"),
    ObjectAsset("v181_m5758_l5_tape_refill_a02", OBJECT_ASSET_DIR / "task_variants/m5758_fill_20261108/l5/misc_tape_refill_a02/sm_misc_tape_refill_a02_01.usd"),
    ObjectAsset("v181_m5758_l3_crossbar_rack", OBJECT_ASSET_DIR / "agent_blender/m5758_crossbar_mug_rack_l3_20261108/asset.usd"),
    ObjectAsset("v181_m5758_l3_d00545_mug_jar", OBJECT_ASSET_DIR / "task_variants/m5758_fill_20261108/l3/mug_d00545/D00545.usd"),
    ObjectAsset("tool_hammer_a01", SIMREADY_DIR / "tool_hammer_a01" / "sm_tool_hammer_a01_01.usd"),
    ObjectAsset("v181_m5758_l2_mug_tree", OBJECT_ASSET_DIR / "task_variants/m057_m058_pair_20261108/d00398/D00398.usd"),
    ObjectAsset("v181_m5758_l4_jewelry_stand", OBJECT_ASSET_DIR / "agent_blender/m5758_jewelry_stand_l4_20261108_r2/asset.usd"),
    ObjectAsset("v181_m5758_l4_measuring_cup", OBJECT_ASSET_DIR / "task_variants/m057_m058_search_20261108/d00504/D00504.usd"),
    ObjectAsset("v181_m2333_d00272", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_d00272/simready_usd/D00272.usd"),
    ObjectAsset("v181_m2333_d00664", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_d00664/simready_usd/D00664.usd"),
    ObjectAsset("v181_m2333_misc_golfball_a01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_misc_golfball_a01/simready_usd/sm_misc_golfBall_a01_01.usd"),
    ObjectAsset("v181_m2333_consumable_hose_shaped_a02", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_consumable_hose_shaped_a02/simready_usd/sm_consumable_hose_shaped_a02_01.usd"),
    ObjectAsset("v181_m2333_cleaning_barsoap_c01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_cleaning_barsoap_c01/simready_usd/sm_cleaning_barSoap_c01_01.usd"),
    ObjectAsset("v181_m2333_d00676", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_d00676/simready_usd/D00676.usd"),
    ObjectAsset("v181_m2333_food_beverage_bottledwater_b01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_food_beverage_bottledwater_b01/simready_usd/sm_food_beverage_bottledWater_b01_01.usd", load_type='articulation'),
    ObjectAsset("v181_m2333_food_beverage_bottledwater_c01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_food_beverage_bottledwater_c01/simready_usd/sm_food_beverage_bottledWater_c01_01.usd", load_type='articulation'),
    ObjectAsset("v181_m2333_d00794", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_d00794/simready_usd/D00794.usd"),
    ObjectAsset("v181_m2333_d00814", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_d00814/simready_usd/D00814.usd"),
    ObjectAsset("v181_m2333_storage_basket_plastic_a01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_storage_basket_plastic_a01/simready_usd/sm_storage_basket_plastic_a01_01.usd", load_type='articulation'),
    ObjectAsset("v181_m2333_servicetool_spraygun_siphonfeed_a01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_servicetool_spraygun_siphonfeed_a01/simready_usd/sm_serviceTool_sprayGun_siphonFeed_a01_01.usd"),
    ObjectAsset("v181_m2333_food_beverage_can_b01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_food_beverage_can_b01/simready_usd/sm_food_beverage_can_b01_01.usd"),
    ObjectAsset("v181_m2333_food_beverage_can_k01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_food_beverage_can_k01/simready_usd/sm_food_beverage_can_k01_01.usd"),
    ObjectAsset("v181_m2333_food_beverage_boxeddrink_a01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_food_beverage_boxeddrink_a01/simready_usd/sm_food_beverage_boxedDrink_a01_01.usd"),
    ObjectAsset("v181_m2333_food_beverage_boxeddrink_b01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_food_beverage_boxeddrink_b01/simready_usd/sm_food_beverage_boxedDrink_b01_01.usd"),
    ObjectAsset("v181_m2333_food_processed_boxedfood_f01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_food_processed_boxedfood_f01/simready_usd/sm_food_processed_boxedFood_f01_01.usd"),
    ObjectAsset("v181_m2333_food_processed_boxedfood_a01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/v181_m2333_food_processed_boxedfood_a01/simready_usd/sm_food_processed_boxedFood_a01_01.usd", load_type='articulation'),
    ObjectAsset("v181_m2333_cabinet_file_c01", OBJECT_ASSET_DIR / "task_variants/m023_m033_fill_20261108/cabinet_file_c01/sm_cabinet_file_c01_01.usd", load_type="articulation", articulation_root_prim_path="/Geometry/body_01_obj_00", scale=(0.6, 0.6, 0.6), joint_pos=(("joint_door_01_joint_00", -1.9198621772), ("joint_door_02_joint_00", 1.9198621772))),
    ObjectAsset("brown_cleaning_cloth", OBJECT_ASSET_DIR / "deformable" / "brown_cleaning_cloth" / "asset.usda", load_type="deformable"),
    ObjectAsset("blue_linen_shirt_flip", OBJECT_ASSET_DIR / "deformable" / "blue_linen_shirt_flip" / "asset.usda", load_type="deformable"),
    ObjectAsset("blue_linen_shirt_fold", OBJECT_ASSET_DIR / "deformable" / "blue_linen_shirt_fold" / "asset.usda", load_type="deformable"),
    ObjectAsset("m078_l2_rect_cleaning_cloth", OBJECT_ASSET_DIR / "deformable" / "m078_l2_rect_cleaning_cloth" / "asset.usda", load_type="deformable"),
    ObjectAsset("m078_l3_round_cleaning_cloth", OBJECT_ASSET_DIR / "deformable" / "m078_l3_round_cleaning_cloth" / "asset.usda", load_type="deformable"),
    ObjectAsset("m078_l4_fabric_placemat", OBJECT_ASSET_DIR / "deformable" / "m078_l4_fabric_placemat" / "asset.usda", load_type="deformable"),
    ObjectAsset("m081_l2_long_terry_towel", OBJECT_ASSET_DIR / "deformable" / "m081_l2_long_terry_towel" / "asset.usda", load_type="deformable"),
    ObjectAsset("m081_l3_square_terry_towel", OBJECT_ASSET_DIR / "deformable" / "m081_l3_square_terry_towel" / "asset.usda", load_type="deformable"),
    ObjectAsset("m081_l4_linen_table_mat", OBJECT_ASSET_DIR / "deformable" / "m081_l4_linen_table_mat" / "asset.usda", load_type="deformable"),
    ObjectAsset("long_terry_towel", OBJECT_ASSET_DIR / "deformable" / "long_terry_towel" / "asset.usda", load_type="deformable"),
    ObjectAsset("composite_dining_napkin", OBJECT_ASSET_DIR / "deformable" / "composite_dining_napkin" / "asset.usda", load_type="deformable"),
    ObjectAsset("simple_table", AGENT_PRIMITIVE_DIR / "simple_table" / "asset.usd"),
    ObjectAsset("simple_table_px_grid", AGENT_BLENDER_DIR / "simple_table_px_grid" / "asset.usd"),
    ObjectAsset("composite_c08_m1_parts_bin", AGENT_BLENDER_DIR / "composite_c08_m1_parts_bin" / "asset.usd"),
    ObjectAsset("composite_v2_c08_plain_repair_bench", AGENT_BLENDER_DIR / "composite_v2_c08_plain_repair_bench" / "asset.usd", contact_offset=0.001, rest_offset=0.0),
    ObjectAsset("composite_v2_c08_tape_measure", AGENT_BLENDER_DIR / "composite_v2_c08_tape_measure" / "asset.usd", contact_offset=0.001, rest_offset=0.0),
    ObjectAsset("composite_v2_c08_hammer_red", AGENT_BLENDER_DIR / "composite_v2_c08_hammer_red" / "asset.usd", contact_offset=0.001, rest_offset=0.0, linear_damping=0.2, angular_damping=2.0),
    ObjectAsset("composite_v2_c08_hammer_blue", AGENT_BLENDER_DIR / "composite_v2_c08_hammer_blue" / "asset.usd", contact_offset=0.001, rest_offset=0.0),
    ObjectAsset("composite_v2_c08_wrench_red", AGENT_BLENDER_DIR / "composite_v2_c08_wrench_red" / "asset.usd", contact_offset=0.001, rest_offset=0.0, linear_damping=0.2, angular_damping=2.0),
    ObjectAsset("composite_v2_c08_wrench_blue", AGENT_BLENDER_DIR / "composite_v2_c08_wrench_blue" / "asset.usd", contact_offset=0.001, rest_offset=0.0),
    ObjectAsset("composite_v2_c08_rear_hooks", AGENT_BLENDER_DIR / "composite_v2_c08_rear_hooks" / "asset.usda", contact_offset=0.001, rest_offset=0.0),
    ObjectAsset("composite_v2_c08_electrical_tape", AGENT_BLENDER_DIR / "composite_v2_c08_electrical_tape" / "asset.usd", contact_offset=0.001, rest_offset=0.0, linear_damping=0.2, angular_damping=2.0),
    ObjectAsset("composite_v2_c07_water_transparent_english", AGENT_BLENDER_DIR / "composite_v2_c07_water_transparent_english" / "asset.usd"),
    ObjectAsset("composite_v2_english_black_pen", AGENT_BLENDER_DIR / "composite_v2_english_black_pen" / "asset.usd", solver_velocity_iteration_count=8),
    ObjectAsset("composite_v2_english_eraser", AGENT_BLENDER_DIR / "composite_v2_english_eraser" / "asset.usd"),
    ObjectAsset("composite_v2_c10_blue_nameplate", AGENT_BLENDER_DIR / "composite_v2_c10_blue_nameplate" / "asset.usd"),
    ObjectAsset("composite_v2_c10_meeting_table_runtime", AGENT_BLENDER_DIR / "composite_v2_c10_meeting_table_runtime" / "asset.usda"),
    ObjectAsset("composite_v2_c09_countertop_hanger", AGENT_BLENDER_DIR / "composite_v2_c09_countertop_hanger" / "asset.usd"),
    ObjectAsset("composite_v2_c09_rice_bowl", AGENT_BLENDER_DIR / "composite_v2_c09_rice_bowl" / "asset.usd"),
    ObjectAsset("composite_v2_c09_wood_spoon", AGENT_BLENDER_DIR / "composite_v2_c09_wood_spoon" / "asset.usd", linear_damping=0.2, angular_damping=2.0),
    ObjectAsset("composite_v2_c09_pasta_server", AGENT_BLENDER_DIR / "composite_v2_c09_pasta_server" / "asset.usd", linear_damping=0.2, angular_damping=2.0),
    ObjectAsset("composite_v2_c09_whisk", AGENT_BLENDER_DIR / "composite_v2_c09_whisk" / "asset.usd", linear_damping=0.2, angular_damping=2.0),
    ObjectAsset("composite_v2_c09_wood_spatula", AGENT_BLENDER_DIR / "composite_v2_c09_wood_spatula" / "asset.usd", linear_damping=0.2, angular_damping=2.0),
    ObjectAsset("composite_v2_c07_hotel_counter", AGENT_BLENDER_DIR / "composite_v2_c07_hotel_counter" / "asset.usd"),
    ObjectAsset("c10_bottle_16seg_6mm", AGENT_BLENDER_DIR / "c10_bottle_16seg_6mm" / "asset.usd", linear_damping=1.0, angular_damping=5.0, solver_position_iteration_count=32, max_linear_velocity=1.5, max_angular_velocity=360.0, max_depenetration_velocity=0.2, max_contact_impulse=0.01),
    ObjectAsset("composite_v2_c06_short_ruler", AGENT_BLENDER_DIR / "composite_v2_c06_short_ruler" / "asset.usd"),
    ObjectAsset("composite_v2_c07_hotel_cart", AGENT_BLENDER_DIR / "composite_v2_c07_hotel_cart" / "asset.usd"),
    ObjectAsset("composite_v2_c07_mini_fridge_depth20", AGENT_BLENDER_DIR / "composite_v2_c07_mini_fridge_depth20" / "asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties("door", ("door_hinge",)),)),
    ObjectAsset("mobile_dual_arm_base", AGENT_BLENDER_DIR / "mobile_dual_arm_base" / "asset.usd", load_type="articulation", joint_pos=(("platform_slide", 0.0),)),
    ObjectAsset("apple", IMAGE2ASSETS_DIR / "apple" / "asset.usd"),
    ObjectAsset("banana", IMAGE2ASSETS_DIR / "banana" / "asset.usd"),
    ObjectAsset("basket", AGENT_BLENDER_DIR / "green_basket" / "asset.usd", load_type="articulation", joint_pos=(("left_handle_hinge", -1.6580627893946132), ("right_handle_hinge", 1.6580627893946132))),
    ObjectAsset("book_don_quixote", IMAGE2ASSETS_DIR / "book_don_quixote" / "asset.usd"),
    ObjectAsset("book_secondhand_time", IMAGE2ASSETS_DIR / "book_secondhand_time" / "asset.usd"),
    ObjectAsset("crumpled_paper", IMAGE2ASSETS_DIR / "crumpled_paper" / "asset.usd"),
    ObjectAsset("mango", IMAGE2ASSETS_DIR / "mango" / "asset.usd"),
    ObjectAsset("marker_black", IMAGE2ASSETS_DIR / "marker_black" / "asset.usd"),
    ObjectAsset("paper_tube", IMAGE2ASSETS_DIR / "paper_tube" / "asset.usd"),
    ObjectAsset("pen_holder", AGENT_BLENDER_DIR / "pen_holder" / "asset.usd"),
    ObjectAsset("plastic_box_red", IMAGE2ASSETS_DIR / "plastic_box_red" / "asset.usd", scale=(1.363670714, 1.235467123, 1.405910581)),
    ObjectAsset("plastic_fork_blue", IMAGE2ASSETS_DIR / "plastic_fork_blue" / "asset.usd"),
    ObjectAsset("plastic_knife_gray", IMAGE2ASSETS_DIR / "plastic_knife_gray" / "asset.usd"),
    ObjectAsset("plastic_knife_green", IMAGE2ASSETS_DIR / "plastic_knife_green" / "asset.usd"),
    ObjectAsset("plastic_mug", IMAGE2ASSETS_DIR / "plastic_mug" / "asset.usd"),
    ObjectAsset("plastic_spoon_blue", IMAGE2ASSETS_DIR / "plastic_spoon_blue" / "asset.usd"),
    ObjectAsset("short_cup_blue", AGENT_BLENDER_DIR / "short_cup_blue" / "asset.usd", contact_offset=0.003, rest_offset=0.0, linear_damping=1.0, angular_damping=5.0, solver_position_iteration_count=32, solver_velocity_iteration_count=1, max_linear_velocity=1.5, max_angular_velocity=360.0, max_depenetration_velocity=1.0, max_contact_impulse=None),
    ObjectAsset("short_cup_green", IMAGE2ASSETS_DIR / "short_cup_green" / "asset.usd"),
    ObjectAsset("short_plastic_cup_gray", AGENT_BLENDER_DIR / "short_plastic_cup_gray" / "asset.usd", contact_offset=0.003, rest_offset=0.0, linear_damping=1.0, angular_damping=5.0, solver_position_iteration_count=32, solver_velocity_iteration_count=1, max_linear_velocity=1.5, max_angular_velocity=360.0, max_depenetration_velocity=1.0, max_contact_impulse=None),
    ObjectAsset("short_plastic_cup_yellow", AGENT_BLENDER_DIR / "short_plastic_cup_yellow" / "asset.usd", contact_offset=0.003, rest_offset=0.0, linear_damping=1.0, angular_damping=5.0, solver_position_iteration_count=32, solver_velocity_iteration_count=1, max_linear_velocity=1.5, max_angular_velocity=360.0, max_depenetration_velocity=1.0, max_contact_impulse=None),
    ObjectAsset("small_plate_blue", IMAGE2ASSETS_DIR / "small_plate_blue" / "asset.usd"),
    ObjectAsset("small_plate_green", IMAGE2ASSETS_DIR / "small_plate_green" / "asset.usd"),
    ObjectAsset("spray_bottle", IMAGE2ASSETS_DIR / "spray_bottle" / "asset.usd"),
    ObjectAsset("starfruit", IMAGE2ASSETS_DIR / "starfruit" / "asset.usd"),
    ObjectAsset("storage_rack", IMAGE2ASSETS_DIR / "storage_rack" / "asset.usd"),
    ObjectAsset("white_plate", IMAGE2ASSETS_DIR / "white_plate" / "asset.usd"),
    ObjectAsset("yellow_plate", IMAGE2ASSETS_DIR / "yellow_plate" / "asset.usd"),
    ObjectAsset("pink_plate", IMAGE2ASSETS_DIR / "pink_plate" / "asset.usd"),
    ObjectAsset("plate_rack", AGENT_BLENDER_DIR / "plate_rack_wide_slots" / "asset.usd"),
    ObjectAsset("red_marker", IMAGE2ASSETS_DIR / "red_marker" / "asset.usd"),
    ObjectAsset("blue_marker", IMAGE2ASSETS_DIR / "blue_marker" / "asset.usd"),
    ObjectAsset("blue_bookshelf", IMAGE2ASSETS_DIR / "blue_bookshelf" / "asset.usd"),
    ObjectAsset("gray_fork", IMAGE2ASSETS_DIR / "gray_fork" / "asset.usd"),
    ObjectAsset("metal_spoon_ast_0211", IMAGE2ASSETS_DIR / "metal_spoon_ast_0211" / "asset.usd"),
    ObjectAsset("gray_spoon", IMAGE2ASSETS_DIR / "gray_spoon" / "asset.usd"),
    ObjectAsset("green_spoon", IMAGE2ASSETS_DIR / "green_spoon" / "asset.usd"),
    ObjectAsset("pink_spoon", IMAGE2ASSETS_DIR / "pink_spoon" / "asset.usd"),
    ObjectAsset("red_water_bottle_transparent", AGENT_BLENDER_DIR / "red_water_bottle_transparent" / "asset.usd"),
    ObjectAsset("blue_water_bottle_transparent", AGENT_BLENDER_DIR / "blue_water_bottle_transparent" / "asset.usd"),
    ObjectAsset("poly_mailer", IMAGE2ASSETS_DIR / "poly_mailer" / "asset.usd"),
    ObjectAsset("white_cup", AGENT_BLENDER_DIR / "white_cup" / "asset.usd", contact_offset=0.003, rest_offset=0.0, linear_damping=1.0, angular_damping=5.0, solver_position_iteration_count=32, solver_velocity_iteration_count=1, max_linear_velocity=1.5, max_angular_velocity=360.0, max_depenetration_velocity=1.0, max_contact_impulse=None),
    ObjectAsset("pink_cup", AGENT_BLENDER_DIR / "pink_cup" / "asset.usd", contact_offset=0.003, rest_offset=0.0, solver_position_iteration_count=32, solver_velocity_iteration_count=1, max_depenetration_velocity=1.0, max_contact_impulse=None),
    ObjectAsset("tall_orange_cup", AGENT_BLENDER_DIR / "tall_orange_cup" / "asset.usd", contact_offset=0.003, rest_offset=0.0, solver_position_iteration_count=32, solver_velocity_iteration_count=1, max_depenetration_velocity=1.0, max_contact_impulse=None),
    ObjectAsset("white_bowl", AGENT_BLENDER_DIR / "white_bowl" / "asset.usd"),
    ObjectAsset("gray_bowl", AGENT_BLENDER_DIR / "gray_bowl" / "asset.usd"),
    ObjectAsset("yellow_bowl", AGENT_BLENDER_DIR / "yellow_bowl" / "asset.usd", contact_offset=0.0005, rest_offset=0.0),
    ObjectAsset("yellow_bowl_stack_original_contacts", OBJECT_ASSET_DIR / "task_variants" / "stack_298_original_contacts" / "yellow_bowl" / "asset.usd"),
    ObjectAsset("green_bowl", AGENT_BLENDER_DIR / "green_bowl" / "asset.usd"),
    ObjectAsset("blue_bowl", AGENT_BLENDER_DIR / "blue_bowl" / "asset.usd"),
    ObjectAsset("pink_bowl", AGENT_BLENDER_DIR / "pink_bowl" / "asset.usd"),
    ObjectAsset("yellow_box", IMAGE2ASSETS_DIR / "yellow_box" / "asset.usd", scale=(1.370923638, 1.214071983, 1.423704987)),
    ObjectAsset("green_box", IMAGE2ASSETS_DIR / "green_box" / "asset.usd", scale=(1.365812795, 1.222641546, 1.413900294)),
    ObjectAsset("purple_box", IMAGE2ASSETS_DIR / "purple_box" / "asset.usd", scale=(1.374538669, 1.232968700, 1.398197945)),
    ObjectAsset("pink_box", IMAGE2ASSETS_DIR / "pink_box" / "asset.usd", scale=(1.396188097, 1.225583992, 1.384811566)),
    ObjectAsset("wipe_whiteboard", AGENT_BLENDER_DIR / "wipe_whiteboard" / "asset.usd", update_fn=object_behaviors.update_wipe_surface, state_factory=object_behaviors.create_wipe_surface_state, sensor_requirements=object_behaviors.wipe_surface_sensor_requirements),
    ObjectAsset("wipe_eraser_black", AGENT_BLENDER_DIR / "wipe_eraser_black" / "asset.usd"),
    ObjectAsset("m089_l1_whiteboard_20261108", OBJECT_ASSET_DIR / "task_variants/m089_state_20261108/m089_l1_whiteboard_20261108/asset.usd", update_fn=object_behaviors.update_wipe_surface, state_factory=object_behaviors.create_wipe_surface_state, sensor_requirements=object_behaviors.wipe_surface_sensor_requirements),
    ObjectAsset("m089_l1_eraser_20261108", OBJECT_ASSET_DIR / "task_variants/m089_state_20261108/m089_l1_eraser_20261108/asset.usd"),
    ObjectAsset("m089_l2_rectangular_board_20261108", AGENT_BLENDER_DIR / "m089_l2_rectangular_board_20261108" / "asset.usd", update_fn=object_behaviors.update_wipe_surface, state_factory=object_behaviors.create_wipe_surface_state, sensor_requirements=object_behaviors.wipe_surface_sensor_requirements),
    ObjectAsset("m089_l2_rectangular_eraser_20261108", AGENT_BLENDER_DIR / "m089_l2_rectangular_eraser_20261108" / "asset.usd"),
    ObjectAsset("m089_l3_arch_eraser_20261108", AGENT_BLENDER_DIR / "m089_l3_arch_eraser_20261108" / "asset.usd"),
    ObjectAsset("m089_l3_oval_board_20261108", AGENT_BLENDER_DIR / "m089_l3_oval_board_20261108" / "asset.usd", update_fn=object_behaviors.update_wipe_surface, state_factory=object_behaviors.create_wipe_surface_state, sensor_requirements=object_behaviors.wipe_surface_sensor_requirements),
    ObjectAsset("m089_l4_sponge_20261108", AGENT_BLENDER_DIR / "m089_l4_sponge_20261108" / "asset.usd"),
    ObjectAsset("m089_l4_whiteboard_20261108", AGENT_BLENDER_DIR / "m089_l4_whiteboard_20261108" / "asset.usd", update_fn=object_behaviors.update_wipe_surface, state_factory=object_behaviors.create_wipe_surface_state, sensor_requirements=object_behaviors.wipe_surface_sensor_requirements),
    ObjectAsset("m089_l5_round_glassboard_20261108", AGENT_BLENDER_DIR / "m089_l5_round_glassboard_20261108" / "asset.usd", update_fn=object_behaviors.update_wipe_surface, state_factory=object_behaviors.create_wipe_surface_state, sensor_requirements=object_behaviors.wipe_surface_sensor_requirements),
    ObjectAsset("m089_l5_t_cleaner_20261108", AGENT_BLENDER_DIR / "m089_l5_t_cleaner_20261108" / "asset.usd"),
    ObjectAsset("dustpan", OBJECT_ASSET_DIR / "task_variants/sweep_contacts_20261021/dustpan/asset.usd"),
    ObjectAsset("m085_m088_brush_short", OBJECT_ASSET_DIR / "agent_blender/m085_m088_brush_short/asset.usd"),
    ObjectAsset("m085_m088_trapezoid_dustpan_l2_20261108", OBJECT_ASSET_DIR / "agent_blender/m085_m088_trapezoid_dustpan_l2_20261108/asset.usd"),
    ObjectAsset("m085_m088_sport_ball", OBJECT_ASSET_DIR / "agent_blender/m085_m088_sport_ball/asset.usd"),
    ObjectAsset("m085_m088_brush_long", OBJECT_ASSET_DIR / "agent_blender/m085_m088_brush_long/asset.usd"),
    ObjectAsset("m085_m088_brush_round", OBJECT_ASSET_DIR / "agent_blender/m085_m088_brush_round/asset.usd"),
    ObjectAsset("m085_m088_brush_t", OBJECT_ASSET_DIR / "agent_blender/m085_m088_brush_t/asset.usd"),
    ObjectAsset("m085_m088_spatula", OBJECT_ASSET_DIR / "agent_blender/m085_m088_spatula/asset.usd"),
    ObjectAsset("m085_m088_dough_scraper", OBJECT_ASSET_DIR / "agent_blender/m085_m088_dough_scraper/asset.usd"),
    ObjectAsset("m085_m088_paper_ball", OBJECT_ASSET_DIR / "agent_blender/m085_m088_paper_ball/asset.usd"),
    ObjectAsset("m085_m088_rugby", OBJECT_ASSET_DIR / "agent_blender/m085_m088_rugby/asset.usd"),
    ObjectAsset("m085_m088_folded_paper", OBJECT_ASSET_DIR / "agent_blender/m085_m088_folded_paper/asset.usd"),
    ObjectAsset("m085_m088_wood_bead", OBJECT_ASSET_DIR / "agent_blender/m085_m088_wood_bead/asset.usd"),
    ObjectAsset("m085_m088_walnut", OBJECT_ASSET_DIR / "agent_blender/m085_m088_walnut/asset.usd"),
    ObjectAsset("m085_m088_nut", OBJECT_ASSET_DIR / "agent_blender/m085_m088_nut/asset.usd"),
    ObjectAsset("m085_m088_key", OBJECT_ASSET_DIR / "agent_blender/m085_m088_key/asset.usd"),
    ObjectAsset("m085_m088_arch_handle_dustpan_l3_20261108", OBJECT_ASSET_DIR / "agent_blender/m085_m088_arch_handle_dustpan_l3_20261108/asset.usd"),
    ObjectAsset("m085_m088_shallow_food_scoop_l4_20261108", OBJECT_ASSET_DIR / "agent_blender/m085_m088_shallow_food_scoop_l4_20261108/asset.usd"),
    ObjectAsset("m085_m088_round_pizza_peel_l5_20261108", OBJECT_ASSET_DIR / "agent_blender/m085_m088_round_pizza_peel_l5_20261108/asset.usd"),
    ObjectAsset("v181full_l1_gray_brush_615af0e62b_natural_r2", OBJECT_ASSET_DIR / "task_variants/sweep_contacts_20261021/gray_brush_v181pilot_l1_v181full_l1_gray_brush_615af0e62b_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_dustpan_1541616478_natural_r2", OBJECT_ASSET_DIR / "task_variants/sweep_contacts_20261021/dustpan_v181pilot_l1_v181full_l1_dustpan_1541616478_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_golf_ball_natural_r2", OBJECT_ASSET_DIR / "agent_blender/golf_ball_v181pilot_l1_v181full_l1_golf_ball_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_crumpled_paper_e4101e38d3_natural_r2", OBJECT_ASSET_DIR / "task_variants/sweep_contacts_20261021/crumpled_paper_v181pilot_l1_v181full_l1_crumpled_paper_e4101e38d3_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_light_green_long_handle_brush_a84c7353ea_natural_r2", OBJECT_ASSET_DIR / "task_variants/sweep_contacts_20261021/light_green_long_handle_brush_v181pilot_l1_v181full_l1_light_green_long_handle_brush_a84c7353ea_natural_r2/asset.usd"),
    ObjectAsset("m084_l5_granule_sampling_scoop", AGENT_BLENDER_DIR / "m084_l5_granule_sampling_scoop/asset.usd"),
    ObjectAsset("m084_l2_d00982_wooden_cooking_spoon", OBJECT_ASSET_DIR / "task_variants/m084_tool_replacement_20261108/d00982/simready_usd/D00982.usd"),
    ObjectAsset("yellow_knife", IMAGE2ASSETS_DIR / "yellow_knife" / "asset.usd"),
    ObjectAsset("blue_knife", IMAGE2ASSETS_DIR / "blue_knife" / "asset.usd"),
    ObjectAsset("pink_knife", IMAGE2ASSETS_DIR / "pink_knife" / "asset.usd"),
    ObjectAsset("green_utility_knife", IMAGE2ASSETS_DIR / "green_utility_knife" / "asset.usd"),
    ObjectAsset("gray_fruit_knife", IMAGE2ASSETS_DIR / "gray_fruit_knife" / "asset.usd"),
    ObjectAsset("red_biscuit_box", IMAGE2ASSETS_DIR / "red_biscuit_box" / "asset.usd"),
    ObjectAsset("yellow_biscuit_box", IMAGE2ASSETS_DIR / "yellow_biscuit_box" / "asset.usd"),
    ObjectAsset("battery", IMAGE2ASSETS_DIR / "battery" / "asset.usd"),
    ObjectAsset("small_tape_roll", IMAGE2ASSETS_DIR / "small_tape_roll" / "asset.usd"),
    ObjectAsset("cola", IMAGE2ASSETS_DIR / "cola" / "asset.usd"),
    ObjectAsset("yellow_bagged_snacks", IMAGE2ASSETS_DIR / "yellow_bagged_snacks" / "asset.usd", scale=(0.7, 0.7, 1.3)),
    ObjectAsset("green_bagged_snacks", IMAGE2ASSETS_DIR / "green_bagged_snacks" / "asset.usd"),
    ObjectAsset("red_bar_snacks", IMAGE2ASSETS_DIR / "red_bar_snacks" / "asset.usd"),
    ObjectAsset("yellow_chips_can", IMAGE2ASSETS_DIR / "yellow_chips_can" / "asset.usd"),
    ObjectAsset("green_chips_can", IMAGE2ASSETS_DIR / "green_chips_can" / "asset.usd"),
    ObjectAsset("sprite", IMAGE2ASSETS_DIR / "sprite" / "asset.usd"),
    ObjectAsset("toothbrush", IMAGE2ASSETS_DIR / "toothbrush" / "asset.usd"),
    ObjectAsset("small_blue_binder_clip", IMAGE2ASSETS_DIR / "small_blue_binder_clip" / "asset.usd"),
    ObjectAsset("remote_control", IMAGE2ASSETS_DIR / "remote_control" / "asset.usd"),
    ObjectAsset("green_medicine_box", IMAGE2ASSETS_DIR / "green_medicine_box" / "asset.usd"),
    ObjectAsset("blue_medicine_box", IMAGE2ASSETS_DIR / "blue_medicine_box" / "asset.usd"),
    ObjectAsset("l_shaped_wrench", IMAGE2ASSETS_DIR / "l_shaped_wrench" / "asset.usd"),
    ObjectAsset("gray_brush", OBJECT_ASSET_DIR / "task_variants/sweep_contacts_20261021/gray_brush/asset.usd"),
    ObjectAsset("light_green_long_handle_brush", OBJECT_ASSET_DIR / "task_variants/sweep_contacts_20261021/light_green_long_handle_brush/asset.usd", scale=(1.240390636, 1.215663433, 0.890123237)),
    ObjectAsset("beige_rack", IMAGE2ASSETS_DIR / "beige_rack" / "asset.usd"),
    ObjectAsset("yellow_basket", IMAGE2ASSETS_DIR / "yellow_basket" / "asset.usd", scale=(1.5, 1.5, 1.0)),
    ObjectAsset("gray_basket", IMAGE2ASSETS_DIR / "gray_basket" / "asset.usd", scale=(1.5, 1.5, 1.0)),
    ObjectAsset("dish_cabinet", AGENT_BLENDER_DIR / "dish_cabinet" / "asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties("doors", ("left_door_hinge", "right_door_hinge")),)),
    ObjectAsset("dish_cabinet_sliding", AGENT_BLENDER_DIR / "dish_cabinet_sliding" / "asset.usd", load_type="articulation", contact_offset=0.001, rest_offset=0.0, joint_properties=(ArticulationJointProperties("slides", ("left_door_slide", "right_door_slide"), static_friction=0.3, dynamic_friction=0.2, viscous_friction=0.5, damping=2.0, effort_limit_sim=5.0),)),
    ObjectAsset("cupboard", AGENT_BLENDER_DIR / "cupboard" / "asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties("hood", ("hood_hinge",)),)),
    ObjectAsset("drawer", AGENT_BLENDER_DIR / "drawer" / "asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties("slides", ("lower_slide", "middle_slide", "upper_slide"), static_friction=3.0, dynamic_friction=2.0, viscous_friction=0.5),)),
    ObjectAsset("magic_cube", AGENT_BLENDER_DIR / "magic_cube" / "asset.usd"),
    ObjectAsset("glasses_case", IMAGE2ASSETS_DIR / "glasses_case" / "asset.usd"),
    ObjectAsset("double_burner_stove", AGENT_BLENDER_DIR / "double_burner_stove" / "asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties("knobs", ("left_knob_joint", "right_knob_joint"), static_friction=0.25, dynamic_friction=0.2, viscous_friction=0.04),)),
    ObjectAsset("compact_twin_burner_stove", AGENT_BLENDER_DIR / "compact_twin_burner_stove" / "asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties("knobs", ("left_knob_joint", "right_knob_joint"), static_friction=0.25, dynamic_friction=0.2, viscous_friction=0.04),)),
    ObjectAsset("block_4cm_red", AGENT_BLENDER_DIR / "block_4cm_red" / "asset.usd"),
    ObjectAsset("block_4cm_orange", AGENT_BLENDER_DIR / "block_4cm_orange" / "asset.usd"),
    ObjectAsset("block_4cm_yellow", AGENT_BLENDER_DIR / "block_4cm_yellow" / "asset.usd"),
    ObjectAsset("block_4cm_blue", AGENT_BLENDER_DIR / "block_4cm_blue" / "asset.usd"),
    ObjectAsset("block_3cm_orange", AGENT_BLENDER_DIR / "block_3cm_orange" / "asset.usd"),
    ObjectAsset("block_3cm_blue", AGENT_BLENDER_DIR / "block_3cm_blue" / "asset.usd"),
    ObjectAsset("golf_ball", AGENT_BLENDER_DIR / "golf_ball" / "asset.usd", contact_offset=0.0005, rest_offset=0.0, angular_damping=0.05),
    ObjectAsset("ball_10mm_white", AGENT_PRIMITIVE_DIR / "ball_10mm_white" / "asset.usd", contact_offset=0.0005, rest_offset=0.0, linear_damping=0.05, angular_damping=0.2, sleep_threshold=0.001, solver_position_iteration_count=32, max_linear_velocity=1.5, max_angular_velocity=360.0, max_depenetration_velocity=0.2),
    ObjectAsset("ball_15mm_yellow", AGENT_PRIMITIVE_DIR / "ball_15mm_yellow" / "asset.usd", contact_offset=0.0075, rest_offset=0.0, linear_damping=0.05, angular_damping=0.2, sleep_threshold=0.001, solver_position_iteration_count=32),
    ObjectAsset("rice_container", AGENT_BLENDER_DIR / "rice_container" / "asset.usd"),
    ObjectAsset("supermarket_shelf_support", OBJECT_ASSET_DIR.parent / "environments" / "supermarket" / "shelf_support.usda"),
    ObjectAsset("retail_shopping_cart", AGENT_BLENDER_DIR / "retail_shopping_cart" / "asset.usd", load_type="articulation", joint_pos=(("cart_slide", 0.0),), joint_properties=(ArticulationJointProperties("cart_guide", ("cart_slide",), static_friction=0.0, dynamic_friction=0.0, viscous_friction=0.0, stiffness=0.0, damping=40.0, effort_limit_sim=100.0),)),
    ObjectAsset("composite_shipping_carton", AGENT_BLENDER_DIR / "composite_shipping_carton" / "asset.usd", load_type="articulation", scale=(1.0, 1.0, 0.6), joint_properties=(ArticulationJointProperties("paper_folds", ("flap_neg_x_hinge", "flap_pos_x_hinge", "flap_neg_y_hinge", "flap_pos_y_hinge"), static_friction=0.04, dynamic_friction=0.025, viscous_friction=0.002),)),
    ObjectAsset("composite_return_basket", AGENT_BLENDER_DIR / "composite_return_basket" / "asset.usd"),
    ObjectAsset("composite_empty_can", AGENT_BLENDER_DIR / "composite_empty_can" / "asset.usd"),
    ObjectAsset("composite_drawer_cabinet", AGENT_BLENDER_DIR / "composite_drawer_cabinet" / "asset.usd", load_type="articulation"),
    ObjectAsset("c05_single_cup_cooker", AGENT_BLENDER_DIR / "c05_single_cup_cooker" / "asset.usd", load_type="articulation", joint_pos=(("lid_hinge", -1.53588974175501), ("start_button_slide", 0.0)), joint_properties=(ArticulationJointProperties("lid", ("lid_hinge",), static_friction=0.02, dynamic_friction=0.014, viscous_friction=0.07), ArticulationJointProperties("start_button", ("start_button_slide",), static_friction=0.0, dynamic_friction=0.0, viscous_friction=0.0, stiffness=600.0, damping=4.0, effort_limit_sim=6.0)), update_fn=object_behaviors.update_cooker, state_factory=object_behaviors.create_cooker_state),
    ObjectAsset("generalization_pinch_edge_board", AGENT_PRIMITIVE_DIR / "generalization_pinch_edge_board" / "asset.usd", contact_offset=0.0005, rest_offset=0.0),
    ObjectAsset("palatial_baking_dish_d00304", OBJECT_ASSET_DIR / "palatial" / "baking_dish_d00304" / "asset.usd"),
    ObjectAsset("palatial_shallow_bowl_d00633", OBJECT_ASSET_DIR / "palatial" / "shallow_bowl_d00633" / "asset.usd"),
    ObjectAsset("palatial_open_box_d00078", OBJECT_ASSET_DIR / "palatial" / "open_box_d00078" / "asset.usd"),
    ObjectAsset("slot524_open_box_d00078", OBJECT_ASSET_DIR / "palatial/open_box_d00078/slot524_100g.usda", scale=(0.36, 0.36, 0.36)),
    ObjectAsset("palatial_storage_tray_d00820", OBJECT_ASSET_DIR / "palatial" / "storage_tray_d00820" / "asset.usd"),
    ObjectAsset("paint_supplies_brush_a01", OBJECT_ASSET_DIR / "simready/paint_supplies_brush_a01/asset.usd"),
    ObjectAsset("kitchenware_cup_b01", OBJECT_ASSET_DIR / "simready/kitchenware_cup_b01/asset.usd"),
    ObjectAsset("kitchenware_bowl_b01", OBJECT_ASSET_DIR / "simready/kitchenware_bowl_b01/asset.usd"),
    ObjectAsset("tool_pliers_a01", OBJECT_ASSET_DIR / "simready/tool_pliers_a01/asset.usd"),
    ObjectAsset("palatial_colander_d00074", OBJECT_ASSET_DIR / "palatial/colander_d00074/D00074.usd"),
    ObjectAsset("palatial_pen_holder_d00599", OBJECT_ASSET_DIR / "palatial/pen_holder_d00599/D00599.usd"),
    ObjectAsset("palatial_cork_coaster_d00212", OBJECT_ASSET_DIR / "palatial/cork_coaster_d00212/D00212.usd"),
    ObjectAsset("dishware_plastic_spoon_a01", SIMREADY_DIR / "dishware_plastic_spoon_a01" / "asset.usd"),
    ObjectAsset("kitchenware_bowl_i01", SIMREADY_DIR / "kitchenware_bowl_i01" / "asset.usd"),
    ObjectAsset("kitchenware_bowl_k01", SIMREADY_DIR / "kitchenware_bowl_k01" / "asset.usd"),
    ObjectAsset("kitchenware_fork_d01", SIMREADY_DIR / "kitchenware_fork_d01" / "asset.usd"),
    ObjectAsset("kitchenware_spoon_b01", SIMREADY_DIR / "kitchenware_spoon_b01" / "asset.usd"),
    ObjectAsset("cleaning_soap_dispenser_e01", SIMREADY_DIR / "cleaning_soap_dispenser_e01" / "asset.usd"),
    ObjectAsset("kitchenware_knife_p01", SIMREADY_DIR / "kitchenware_knife_p01" / "asset.usd"),
    ObjectAsset("container_system_sterilising_c01", SIMREADY_DIR / "container_system_sterilising_c01" / "asset.usd"),
    ObjectAsset("container_system_sterilising_d01", SIMREADY_DIR / "container_system_sterilising_d01" / "asset.usd"),
    ObjectAsset("cleaning_caddy_a01", SIMREADY_DIR / "cleaning_caddy_a01" / "asset.usd"),
    ObjectAsset("kitchenware_spoon_e01", SIMREADY_DIR / "kitchenware_spoon_e01" / "asset.usd"),
    ObjectAsset("hand_tool_screwdriver_slotted_4mm_a01", SIMREADY_DIR / "hand_tool_screwdriver_slotted_4mm_a01" / "asset.usd"),
    ObjectAsset("hand_tool_wrench_combination_a01", SIMREADY_DIR / "hand_tool_wrench_combination_a01" / "asset.usd"),
    ObjectAsset("paint_supplies_palletknife_a01", SIMREADY_DIR / "paint_supplies_palletknife_a01" / "asset.usd"),
    ObjectAsset("paint_supplies_palletknife_a04", SIMREADY_DIR / "paint_supplies_palletknife_a04" / "asset.usd"),
    ObjectAsset("instrument_forceps_a01", SIMREADY_DIR / "instrument_forceps_a01" / "asset.usd"),
    ObjectAsset("composite_paper_recycling_bin", AGENT_BLENDER_DIR / "composite_paper_recycling_bin" / "asset.usd"),
    ObjectAsset("composite_thick_handle_screwdriver", AGENT_BLENDER_DIR / "composite_thick_handle_screwdriver" / "asset.usd"),
    ObjectAsset("double_way_switch_panel", AGENT_BLENDER_DIR / "double_way_switch_panel" / "asset.usd", load_type="articulation", contact_offset=0.001, rest_offset=0.0, joint_pos=(("left_rocker_hinge", 0.2617993878), ("right_rocker_hinge", 0.2617993878)), joint_properties=(ArticulationJointProperties("rockers", ("left_rocker_hinge", "right_rocker_hinge"), static_friction=0.001, dynamic_friction=0.0007, viscous_friction=0.0002, stiffness=0.025, damping=0.0015, effort_limit_sim=0.02, target_position=0.2617993878),), update_fn=object_behaviors.update_rocker_switch, state_factory=object_behaviors.create_rocker_switch_state),
    ObjectAsset("m077_l2_rectangular_rocker", AGENT_BLENDER_DIR / "m077_l2_rectangular_rocker" / "asset.usd", load_type="articulation", contact_offset=0.001, rest_offset=0.0, joint_pos=(("left_rocker_hinge", 0.2617993878), ("right_rocker_hinge", 0.2617993878)), joint_properties=(ArticulationJointProperties("rockers", ("left_rocker_hinge", "right_rocker_hinge"), static_friction=0.001, dynamic_friction=0.0007, viscous_friction=0.0002, stiffness=0.025, damping=0.0015, effort_limit_sim=0.02, target_position=0.2617993878),), update_fn=object_behaviors.update_rocker_switch, state_factory=object_behaviors.create_rocker_switch_state),
    ObjectAsset("m077_l3_capsule_rocker", AGENT_BLENDER_DIR / "m077_l3_capsule_rocker" / "asset.usd", load_type="articulation", contact_offset=0.001, rest_offset=0.0, joint_pos=(("left_rocker_hinge", 0.2617993878), ("right_rocker_hinge", 0.2617993878)), joint_properties=(ArticulationJointProperties("rockers", ("left_rocker_hinge", "right_rocker_hinge"), static_friction=0.001, dynamic_friction=0.0007, viscous_friction=0.0002, stiffness=0.025, damping=0.0015, effort_limit_sim=0.02, target_position=0.2617993878),), update_fn=object_behaviors.update_rocker_switch, state_factory=object_behaviors.create_rocker_switch_state),
    ObjectAsset("m077_l4_rectangular_vent", AGENT_BLENDER_DIR / "m077_l4_rectangular_vent" / "asset.usd", load_type="articulation", contact_offset=0.001, rest_offset=0.0, joint_pos=(("left_rocker_hinge", 0.5235987756), ("right_rocker_hinge", 0.5235987756)), joint_properties=(ArticulationJointProperties("rockers", ("left_rocker_hinge", "right_rocker_hinge"), static_friction=0.001, dynamic_friction=0.0007, viscous_friction=0.0002, stiffness=0.025, damping=0.0015, effort_limit_sim=0.02, target_position=0.5235987756),), update_fn=object_behaviors.update_rocker_switch, state_factory=object_behaviors.create_rocker_switch_state),
    ObjectAsset("m077_l5_circular_vent", AGENT_BLENDER_DIR / "m077_l5_circular_vent" / "asset.usd", load_type="articulation", contact_offset=0.001, rest_offset=0.0, joint_pos=(("left_rocker_hinge", 0.5235987756), ("right_rocker_hinge", 0.5235987756)), joint_properties=(ArticulationJointProperties("rockers", ("left_rocker_hinge", "right_rocker_hinge"), static_friction=0.001, dynamic_friction=0.0007, viscous_friction=0.0002, stiffness=0.025, damping=0.0015, effort_limit_sim=0.02, target_position=0.5235987756),), update_fn=object_behaviors.update_rocker_switch, state_factory=object_behaviors.create_rocker_switch_state),
    ObjectAsset("wood_shelf", AGENT_BLENDER_DIR / "wood_shelf" / "asset.usd"),
    ObjectAsset("m052_m056_l2_vertical_file_rack", AGENT_BLENDER_DIR / "m052_m056_l2_vertical_file_rack" / "asset.usd"),
    ObjectAsset("m052_m056_l2_closed_book", AGENT_BLENDER_DIR / "m052_m056_l2_closed_book" / "asset.usd"),
    ObjectAsset("m052_m056_l3_fan_book_rack", AGENT_BLENDER_DIR / "m052_m056_l3_fan_book_rack" / "asset.usd"),
    ObjectAsset("m052_m056_l3_half_open_book", AGENT_BLENDER_DIR / "m052_m056_l3_half_open_book" / "asset.usd"),
    ObjectAsset("m052_m056_l4_cutting_board_rack", AGENT_BLENDER_DIR / "m052_m056_l4_cutting_board_rack" / "asset.usd"),
    ObjectAsset("m052_m056_l4_cutting_board", AGENT_BLENDER_DIR / "m052_m056_l4_cutting_board" / "asset.usd"),
    ObjectAsset("m052_m056_l5_scraper_slot_stand", AGENT_BLENDER_DIR / "m052_m056_l5_scraper_slot_stand" / "asset.usd"),
    ObjectAsset("m052_m056_l5_t_handle_scraper", AGENT_BLENDER_DIR / "m052_m056_l5_t_handle_scraper" / "asset.usd"),
    ObjectAsset("isaaclab_factory_nut_m16", ISAACLAB_OFFICIAL_DIR / "nut_thread" / "factory_nut_m16.usd", load_type="articulation", articulation_root_prim_path="/factory_nut_loose"),
    ObjectAsset("geniesim_glue_carton_000", OBJECT_ASSET_DIR / "geniesim" / "geniesim_glue_carton_000" / "asset.usda"),
    ObjectAsset("pilot_m034_l2_base", OBJECT_ASSET_DIR / "simready/kitchenware_bowl_b01/asset.usd", scale=(0.6995280084894685, 0.6995280084894685, 0.6995280084894685)),
    ObjectAsset("pilot_m034_l2_middle", OBJECT_ASSET_DIR / "simready/kitchenware_bowl_m01/asset.usd", scale=(1.2274134619530506, 1.2274134619530506, 1.2274134619530506)),
    ObjectAsset("pilot_m034_l2_top", OBJECT_ASSET_DIR / "simready/kitchenware_bowl_q01/asset.usd", scale=(0.930769264909644, 0.930769264909644, 0.930769264909644)),
    ObjectAsset("pilot_m034_l4_base", OBJECT_ASSET_DIR / "simready/pilot_m034_l4_base/D00323.usd", scale=(0.42696137227937525, 0.42696137227937525, 0.42696137227937525)),
    ObjectAsset("pilot_m034_l4_middle", OBJECT_ASSET_DIR / "simready/pilot_m034_l4_middle/D00323.usd", scale=(0.42696137227937525, 0.42696137227937525, 0.42696137227937525)),
    ObjectAsset("pilot_m034_l4_top", OBJECT_ASSET_DIR / "simready/pilot_m034_l4_top/D00323.usd", scale=(0.42696137227937525, 0.42696137227937525, 0.42696137227937525)),
    ObjectAsset("pilot_m034_l5_base", OBJECT_ASSET_DIR / "simready/pilot_m034_l5_base/D00536.usd", scale=(0.3944053212501509, 0.3944053212501509, 0.3944053212501509)),
    ObjectAsset("pilot_m034_l5_middle", OBJECT_ASSET_DIR / "simready/pilot_m034_l5_middle/D00536.usd", scale=(0.3944053212501509, 0.3944053212501509, 0.3944053212501509)),
    ObjectAsset("pilot_m034_l5_top", OBJECT_ASSET_DIR / "simready/pilot_m034_l5_top/D00536.usd", scale=(0.3944053212501509, 0.3944053212501509, 0.3944053212501509)),
    ObjectAsset("pilot_m044_l2_tool", OBJECT_ASSET_DIR / "simready/kitchenware_knife_p01/asset.usd", scale=(0.719891164365696, 0.719891164365696, 0.719891164365696)),
    ObjectAsset("pilot_m044_l4_tool", OBJECT_ASSET_DIR / "simready/paint_supplies_palletknife_a04/asset.usd", scale=(1.0294141196522428, 1.0294141196522428, 1.0294141196522428)),
    ObjectAsset("palatial_d00221_cup", SIMREADY_DIR / "palatial_d00221_cup" / "asset.usd"),
    ObjectAsset("palatial_d00160_coffee_mug", SIMREADY_DIR / "palatial_d00160_coffee_mug" / "asset.usd"),
    ObjectAsset("pilot_m037_l2_cup", OBJECT_ASSET_DIR / "simready/pilot_m037_l2_cup/D00732.usd", scale=(0.7507234796404519, 0.7507234796404519, 0.7507234796404519)),
    ObjectAsset("pilot_m037_l2_plate", OBJECT_ASSET_DIR / "simready/pilot_m037_l2_plate/D00623.usd", scale=(1.0512607437487567, 1.0512607437487567, 1.0512607437487567)),
    ObjectAsset("pilot_m037_l3_cup", OBJECT_ASSET_DIR / "simready/pilot_m037_l3_cup/D00804.usd", scale=(0.756400069531887, 0.756400069531887, 0.756400069531887)),
    ObjectAsset("pilot_m037_l3_plate", OBJECT_ASSET_DIR / "simready/pilot_m037_l3_plate/D00885.usd", scale=(0.8220759386937702, 0.8220759386937702, 0.8220759386937702)),
    ObjectAsset("pilot_m037_l4_plate", OBJECT_ASSET_DIR / "simready/pilot_m037_l4_plate/D00676.usd", scale=(0.6313461975932666, 0.6313461975932666, 0.6313461975932666)),
    ObjectAsset("pilot_m037_l5_bowl", OBJECT_ASSET_DIR / "simready/pilot_m037_l5_bowl/D00536.usd", scale=(0.3944053212501509, 0.3944053212501509, 0.3944053212501509)),
    ObjectAsset("pilot_m037_l5_cup", OBJECT_ASSET_DIR / "simready/cleaning_sponge_b01/asset.usd", scale=(0.5468120545725016, 0.5468120545725016, 0.5468120545725016)),
    ObjectAsset("pilot_m037_l5_plate", OBJECT_ASSET_DIR / "simready/pilot_m037_l5_plate/D00255.usd", scale=(0.4543471631481708, 0.4543471631481708, 0.4543471631481708)),
    ObjectAsset("v181_m039_042_round_board", OBJECT_ASSET_DIR / "task_variants/m039_042_empty_20261108/v181_m039_042_round_board/asset.usd"),
    ObjectAsset("v181_m039_042_cooking_knife", OBJECT_ASSET_DIR / "task_variants/m039_042_empty_20261108/v181_m039_042_cooking_knife/asset.usd"),
    ObjectAsset("v181_m039_042_scoop", OBJECT_ASSET_DIR / "task_variants/m039_042_empty_20261108/v181_m039_042_scoop/asset.usd"),
    ObjectAsset("v181_m039_042_cube_carton", OBJECT_ASSET_DIR / "task_variants/m039_042_empty_20261108/v181_m039_042_cube_carton/asset.usd"),
    ObjectAsset("v181_targets_l2_d00054_bowl", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00054_bowl/simready_usd/D00054.usd"),
    ObjectAsset("v181_targets_l2_food_beverage_bottledwater_b01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/food_beverage_bottledWater_b01/simready_usd/sm_food_beverage_bottledWater_b01_01.usd", load_type="articulation", articulation_root_prim_path="/Geometry/sm_food_beverage_bottledWater_b01_body_obj_00"),
    ObjectAsset("v181_targets_l4_d00323_fruit_basket", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00323_fruit_basket/simready_usd/D00323.usd"),
    ObjectAsset("v181_targets_l4_d00664_dish_soap_bottle", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00664_dish_soap_bottle/simready_usd/D00664.usd"),
    ObjectAsset("v181_targets_l4_box_cube_a01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/box_cube_a01/simready_usd/sm_box_cube_a01_01.usd"),
    ObjectAsset("v181_targets_l4_d00600_pencil_holder", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00600_pencil_holder/simready_usd/D00600.usd"),
    ObjectAsset("v181_targets_l4_d00588_paper_towel_roll", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00588_paper_towel_roll/simready_usd/D00588.usd"),
    ObjectAsset("v181_targets_l4_paint_supplies_palletknife_a01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/paint_supplies_palletknife_a01/simready_usd/sm_paint_supplies_palletknife_a01_01.usd"),
    ObjectAsset("v181_targets_l4_handtool_pry_bar_flat_a01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/handTool_pry_bar_flat_a01/simready_usd/sm_handTool_pry_bar_flat_a01_01.usd"),
    ObjectAsset("v181_targets_l4_food_produce_potato_a01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/food_produce_potato_a01/simready_usd/sm_food_produce_potato_a01_01.usd"),
    ObjectAsset("v181_targets_l4_hardware_bracket_smallcorner_a01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/hardware_bracket_smallCorner_a01/simready_usd/sm_hardware_bracket_smallCorner_a01_01.usda"),
    ObjectAsset("v181_targets_l4_d00956_wooden_cup", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00956_wooden_cup/simready_usd/D00956.usd"),
    ObjectAsset("v181_targets_l2_d00732_small_cup", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00732_small_cup/simready_usd/D00732.usd"),
    ObjectAsset("v181_targets_l2_d00117_ceramic_mug", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00117_ceramic_mug/simready_usd/D00117.usd"),
    ObjectAsset("v181_targets_l2_d00512_metal_cup", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00512_metal_cup/simready_usd/D00512.usd"),
    ObjectAsset("v181_targets_l2_d00401_parchment_roll", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00401_parchment_roll/simready_usd/D00401.usd"),
    ObjectAsset("v181_targets_l2_d00052_butter_knife", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00052_butter_knife/simready_usd/D00052.usd"),
    ObjectAsset("v181_targets_l2_handtool_knife_retractableblade_a01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/handTool_knife_retractableBlade_a01/simready_usd/sm_handTool_knife_retractableBlade_a01_01.usd", load_type="articulation", articulation_root_prim_path="/Geometry/body_01_obj_00"),
    ObjectAsset("v181_targets_l2_food_produce_mango_g01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/food_produce_mango_g01/simready_usd/sm_food_produce_mango_g01_01.usd"),
    ObjectAsset("v181_targets_l2_tools_clamp_large_a01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/tools_clamp_large_a01/simready_usd/sm_tools_clamp_large_a01_01.usda", load_type="articulation", articulation_root_prim_path="/Geometry/part_clampLeg_02_obj_00"),
    ObjectAsset("v181_targets_l2_misc_tape_refill_a01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/misc_tape_refill_a01/simready_usd/sm_misc_tape_refill_a01_01.usd"),
    ObjectAsset("v181_targets_l2_dishware_plastic_fork_a01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/dishware_plastic_fork_a01/simready_usd/sm_dishware_plastic_fork_a01_01.usd"),
    ObjectAsset("v181_targets_l2_consumable_lightbulb_c5w_a01", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/consumable_lightBulb_c5w_a01/simready_usd/sm_consumable_lightBulb_c5w_a01_01.usd", load_type="articulation", articulation_root_prim_path="/Geometry/body_01_obj_00"),
    ObjectAsset("v181_targets_l2_d00599_pen_holder", OBJECT_ASSET_DIR / "task_variants/v181_targets_20261108/d00599_pen_holder/simready_usd/D00599.usd"),
    ObjectAsset("v181_full_l2_wooden_toy_cube", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l2_wooden_toy_cube/IsaacSim_asset_69f812cbd09344200f08a82f.usd"),
    ObjectAsset("v181_full_l2_beverage_can", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l2_beverage_can/simready_usd/sm_food_beverage_can_b01_01.usd"),
    ObjectAsset("v181_full_l2_bowl_k01", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l2_bowl_k01/simready_usd/sm_kitchenware_bowl_k01_01.usd"),
    ObjectAsset("v181_full_l2_open_storage_box_d00820", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l2_open_storage_box_d00820/simready_usd/D00820.usd"),
    ObjectAsset("v181_full_l2_water_bottle", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l2_water_bottle/simready_usd/sm_food_beverage_bottledWater_c01_01.usd", load_type="articulation", articulation_root_prim_path="/Geometry/sm_food_beverage_bottledWater_c01_body_obj_00"),
    ObjectAsset("v181_full_l2_plate_d00623", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l2_plate_d00623/simready_usd/D00623.usd"),
    ObjectAsset("v181_full_l2_bowl_b01", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l2_bowl_b01/simready_usd/sm_kitchenware_bowl_b01_01.usd"),
    ObjectAsset("v181_full_l4_chalk_stick", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l4_chalk_stick/simready_usd/sm_stationery_chalk_stick_a01_01.usd"),
    ObjectAsset("v181_full_l4_pillar_candle", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l4_pillar_candle/simready_usd/sm_decor_candle_k01_01.usd"),
    ObjectAsset("v181_full_l4_d00880_tray", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l4_d00880_tray/IsaacSim_asset_69f6b4547f5104dbf2bb6568.usd"),
    ObjectAsset("v181_full_l4_forked_pry_bar", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l4_forked_pry_bar/simready_usd/sm_handTool_pry_bar_metal_fork_a01_01.usd"),
    ObjectAsset("v181_full_l4_measuring_jug", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l4_measuring_jug/IsaacSim_asset_6a844517a08484187f64dfd4.usd"),
    ObjectAsset("v181_full_l4_round_cutting_board", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l4_round_cutting_board/simready_usd/D00676.usd"),
    ObjectAsset("v181_full_l4_doughnut", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l4_doughnut/IsaacSim_asset_69f23ab159057a93105f4b89.usd"),
    ObjectAsset("v181_full_l4_air_system_filter", OBJECT_ASSET_DIR / "task_variants/v181_full_scene_20261108/v181_full_l4_air_system_filter/simready_usd/sm_airSystem_air_filter_c01_01.usd"),
    ObjectAsset("v181_m046_m051_water_bottle", OBJECT_ASSET_DIR / "task_variants/m046_m051_fix_20261108/water_bottle/sm_food_beverage_bottledWater_b01_01.usd", load_type="articulation", articulation_root_prim_path="/Geometry/sm_food_beverage_bottledWater_b01_body_obj_00"),
    ObjectAsset("m046_m051_fix_l2_m049_instrument_spoon", OBJECT_ASSET_DIR / "task_variants/m046_m051_fix_20261108/m049_instrument_spoon/simready_usd/sm_instrument_spoon_a01_01.usd"),
    ObjectAsset("v181_m053_055_cutlery_holder", OBJECT_ASSET_DIR / "task_variants/m053_055_empty_20261108/v181_m053_055_cutlery_holder/asset.usd"),
    ObjectAsset("v181_m053_055_broad_marker_solid", OBJECT_ASSET_DIR / "task_variants/m053_055_empty_20261108/v181_m053_055_broad_marker_solid/asset.usd"),
    ObjectAsset("v181_m053_055_palletknife_solid", OBJECT_ASSET_DIR / "task_variants/m053_055_empty_20261108/v181_m053_055_palletknife_solid/asset.usd"),
    ObjectAsset("vertical_pairs_d00043_utensil_holder", OBJECT_ASSET_DIR / "task_variants/vertical_insert_pairs_20261108/vertical_pairs_d00043_utensil_holder/simready_usd/D00043.usd"),
    ObjectAsset("vertical_pairs_d00415_utensil_holder", OBJECT_ASSET_DIR / "task_variants/vertical_insert_pairs_20261108/vertical_pairs_d00415_utensil_holder/simready_usd/D00415.usd"),
    ObjectAsset("vertical_pairs_d00133_chopstick", OBJECT_ASSET_DIR / "task_variants/vertical_insert_pairs_20261108/vertical_pairs_d00133_chopstick/simready_usd/D00133.usd"),
    ObjectAsset("v181full_l2_dish_rack", OBJECT_ASSET_DIR / "task_variants/plate_handover_pairs_20261108/v181full_l2_dish_rack/simready_usd/IsaacSim_asset_69f238cf59057a93105f1680.usd"),
    ObjectAsset("v181full_l2_plate_d00623", OBJECT_ASSET_DIR / "task_variants/plate_handover_pairs_20261108/v181full_l2_plate_d00623/simready_usd/D00623.usd", scale=(1.0512607437487567,) * 3),
    ObjectAsset("plate_pairs_l3_fan_stand_20261108", OBJECT_ASSET_DIR / "agent_primitive/plate_pairs_l3_fan_stand_20261108/asset.usd"),
    ObjectAsset("plate_pairs_l4_coaster_stand_20261108", OBJECT_ASSET_DIR / "agent_primitive/plate_pairs_l4_coaster_stand_20261108/asset.usd"),
    ObjectAsset("m055_repair_l2_alcohol_lemon_yellow", OBJECT_ASSET_DIR / "task_variants/m055_repair_20261108/l2_alcohol_lemon_yellow_registered/asset.usd"),
    ObjectAsset("m055_repair_l2_alcohol_prussian_blue", OBJECT_ASSET_DIR / "task_variants/m055_repair_20261108/l2_alcohol_prussian_blue_registered/asset.usd"),
    ObjectAsset("m055_repair_l2_alcohol_violet", OBJECT_ASSET_DIR / "task_variants/m055_repair_20261108/l2_alcohol_violet_registered/asset.usd"),
    ObjectAsset("m055_repair_l2_pencil_holder_d00600", OBJECT_ASSET_DIR / "task_variants/m055_repair_20261108/l2_pencil_holder_d00600/simready_usd/D00600.usd"),
    ObjectAsset("m055_repair_l4_drinking_cup", OBJECT_ASSET_DIR / "task_variants/m055_repair_20261108/l4_drinking_cup/simready_usd/sm_kitchenware_cup_a01_01.usd"),
    ObjectAsset("m075_l4_office_printer", OBJECT_ASSET_DIR / "task_variants/m075_l4_20261108/office_printer/sm_computer_printer_office_a01_01.usd"),
    ObjectAsset(asset_id="m5965_drawer_l2_three_drawer_cabinet", usd_path=OBJECT_ASSET_DIR / "agent_primitive/m5965_drawer_l2_three_drawer_cabinet/asset.usd", load_type="articulation"),
    ObjectAsset(asset_id="m5965_hinged_l2_labware_cabinet_a01", usd_path=OBJECT_ASSET_DIR / "task_variants/m059_m065_fix_20261108/m5965_hinged_l2_labware_cabinet_a01/sm_labware_cabinet_a01_01.usda", load_type="articulation", articulation_root_prim_path="/Geometry/part_mainBody_obj_00"),
    ObjectAsset(asset_id="m5965_hinged_l3_d00092", usd_path=OBJECT_ASSET_DIR / "task_variants/m059_m065_fix_20261108/m5965_hinged_l3_d00092/D00092.usd", load_type="articulation", articulation_root_prim_path="/part_00"),
    ObjectAsset(asset_id="m5965_hinged_l4_d00516", usd_path=OBJECT_ASSET_DIR / "task_variants/m059_m065_fix_20261108/m5965_hinged_l4_d00516/D00516.usd", load_type="articulation", articulation_root_prim_path="/part_00"),
    ObjectAsset(asset_id="m5965_hood_l2_storage_container", usd_path=OBJECT_ASSET_DIR / "task_variants/m059_m065_fix_20261108/d00817_storage_container/D00817.usd", load_type="articulation", articulation_root_prim_path="/container_body"),
    ObjectAsset(asset_id="m5965_hood_l4_bread_maker_d00151", usd_path=OBJECT_ASSET_DIR / "task_variants/m059_m065_fix_20261108/d00151_bread_maker/D00151.usd", load_type="articulation", articulation_root_prim_path="/part_00"),
    ObjectAsset("m076_l3_round_hotplate", OBJECT_ASSET_DIR / "agent_blender/m076_l3_round_hotplate/asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties("passive_controls", ("control_joint",), static_friction=0.003, dynamic_friction=0.002, viscous_friction=0.0001),)),
    ObjectAsset("m076_l4_audio_controller", OBJECT_ASSET_DIR / "agent_blender/m076_l4_audio_controller/asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties("passive_controls", ("control_joint", "secondary_control_joint"), static_friction=0.003, dynamic_friction=0.002, viscous_friction=0.0001),)),
    ObjectAsset("m076_l5_handwheel_valve", OBJECT_ASSET_DIR / "agent_blender/m076_l5_handwheel_valve/asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties("passive_controls", ("control_joint",), static_friction=0.003, dynamic_friction=0.002, viscous_friction=0.0001),)),
    ObjectAsset("m5960_v2_l2", OBJECT_ASSET_DIR / "agent_primitive/m5960_v2_l2/asset.usd", load_type="articulation"),
    ObjectAsset("m5960_v2_l3", OBJECT_ASSET_DIR / "agent_primitive/m5960_v2_l3/asset.usd", load_type="articulation"),
    ObjectAsset("m5960_v2_l4", OBJECT_ASSET_DIR / "agent_primitive/m5960_v2_l4/asset.usd", load_type="articulation"),
    ObjectAsset("m5960_v2_l5", OBJECT_ASSET_DIR / "agent_primitive/m5960_v2_l5/asset.usd", load_type="articulation"),
    ObjectAsset("m6164_l5_birdcage", OBJECT_ASSET_DIR / "agent_blender/m6164_l5_birdcage/asset.usd", load_type="articulation"),
    ObjectAsset("m065_l3_lidded_bin", OBJECT_ASSET_DIR / "agent_blender/m065_l3_lidded_bin/asset.usd", load_type="articulation"),
    ObjectAsset("m065_l5_kettle_grill_yaxis", OBJECT_ASSET_DIR / "agent_blender/m065_l5_kettle_grill_yaxis/asset.usd", load_type="articulation"),
    ObjectAsset("m062_l5_syringe_pump", OBJECT_ASSET_DIR / "agent_blender/m062_l5_syringe_pump/asset.usd", load_type="articulation"),
    ObjectAsset("m063_l5_sliding_paper_cutter", OBJECT_ASSET_DIR / "agent_blender/m063_l5_sliding_paper_cutter/asset.usd", load_type="articulation"),
    ObjectAsset("m039_l1_small_plate_blue", OBJECT_ASSET_DIR / "task_variants/m039_all_levels/m039_l1_small_plate_blue/asset.usd"),
    ObjectAsset("m039_l1_pink_plate", OBJECT_ASSET_DIR / "task_variants/m039_all_levels/m039_l1_pink_plate/asset.usd"),
    ObjectAsset("m039_l1_yellow_bagged_snacks", OBJECT_ASSET_DIR / "task_variants/m039_all_levels/m039_l1_yellow_bagged_snacks/asset.usd"),
    ObjectAsset("m039_l1_green_bagged_snacks", OBJECT_ASSET_DIR / "task_variants/m039_all_levels/m039_l1_green_bagged_snacks/asset.usd"),
    ObjectAsset("m039_l1_red_bar_snacks", OBJECT_ASSET_DIR / "task_variants/m039_all_levels/m039_l1_red_bar_snacks/asset.usd"),
    ObjectAsset("m039_l2_blue_plate", AGENT_BLENDER_DIR / "m039_l2_blue_plate/asset.usd"),
    ObjectAsset("m039_l2_coral_plate", AGENT_BLENDER_DIR / "m039_l2_coral_plate/asset.usd"),
    ObjectAsset("m039_l2_cracker_pouch", AGENT_BLENDER_DIR / "m039_l2_cracker_pouch/asset.usd"),
    ObjectAsset("m039_l2_nut_pouch", AGENT_BLENDER_DIR / "m039_l2_nut_pouch/asset.usd"),
    ObjectAsset("m039_l2_wafer_bar", AGENT_BLENDER_DIR / "m039_l2_wafer_bar/asset.usd"),
    ObjectAsset("m039_l3_blue_rect_plate", AGENT_BLENDER_DIR / "m039_l3_blue_rect_plate/asset.usd"),
    ObjectAsset("m039_l3_coral_rect_plate", AGENT_BLENDER_DIR / "m039_l3_coral_rect_plate/asset.usd"),
    ObjectAsset("m039_l3_cracker_tub", AGENT_BLENDER_DIR / "m039_l3_cracker_tub/asset.usd"),
    ObjectAsset("m039_l3_nut_tub", AGENT_BLENDER_DIR / "m039_l3_nut_tub/asset.usd"),
    ObjectAsset("m039_l3_round_cookie", AGENT_BLENDER_DIR / "m039_l3_round_cookie/asset.usd"),
    ObjectAsset("m039_l4_yellow_wipes", AGENT_BLENDER_DIR / "m039_l4_yellow_wipes/asset.usd"),
    ObjectAsset("m039_l4_green_wipes", AGENT_BLENDER_DIR / "m039_l4_green_wipes/asset.usd"),
    ObjectAsset("m039_l4_wrapped_soap", AGENT_BLENDER_DIR / "m039_l4_wrapped_soap/asset.usd"),
    ObjectAsset("m039_l5_blue_parts_tray", AGENT_BLENDER_DIR / "m039_l5_blue_parts_tray/asset.usd"),
    ObjectAsset("m039_l5_orange_parts_tray", AGENT_BLENDER_DIR / "m039_l5_orange_parts_tray/asset.usd"),
    ObjectAsset("m039_l5_yellow_tape_measure", AGENT_BLENDER_DIR / "m039_l5_yellow_tape_measure/asset.usd"),
    ObjectAsset("m039_l5_green_tape_measure", AGENT_BLENDER_DIR / "m039_l5_green_tape_measure/asset.usd"),
    ObjectAsset("m039_l5_hex_nut", AGENT_BLENDER_DIR / "m039_l5_hex_nut/asset.usd"),
    ObjectAsset("m076_small_flat_pan", OBJECT_ASSET_DIR / "agent_blender/m076_small_flat_pan/asset.usd"),
    ObjectAsset("m082_m084_l2_d00270_bowl", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/d00270/simready_usd/D00270.usd"),
    ObjectAsset("m082_m084_l5_d00304_flour_tray", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/d00304/simready_usd/D00304.usd"),
    ObjectAsset("m082_m084_l2_d00514_metal_spoon", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/d00514/simready_usd/D00514.usd"),
    ObjectAsset("m082_m084_l3_d00521_scoop", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/d00521/simready_usd/D00521.usd"),
    ObjectAsset("m082_m084_l5_d00534_mortar_bowl", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/d00534/simready_usd/D00534.usd"),
    ObjectAsset("m082_m084_l5_d00953_wooden_box", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/d00953/simready_usd/D00953.usd"),
    ObjectAsset("m082_m084_l2_dishware_plastic_cup", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/plastic_cup_complete/sm_dishware_plastic_cup_a01_01.usd"),
    ObjectAsset("m084_l2_scoop_source_d00820_pad", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/m084_l2_scoop_source_d00820_pad/simready_usd/D00820.usd"),
    ObjectAsset("m084_l5_scoop_source_sterilising_d03_pad", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/m084_l5_scoop_source_sterilising_d03_pad/simready_usd/sm_container_system_sterilising_d03_01.usd"),
    ObjectAsset("m084_l4_measuring_spoon_d00162", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/m084_l4_measuring_spoon_d00162/simready_usd/D00162.usd"),
    ObjectAsset("m084_l4_scoop_source_sterilising_c01_pad", OBJECT_ASSET_DIR / "task_variants/m082_m084_fill_20261108/m084_l4_scoop_source_sterilising_c01_pad/asset.usd"),
    ObjectAsset("v181full_l1_battery_natural_r2", OBJECT_ASSET_DIR / "image2assets/battery_v181pilot_l1_v181full_l1_battery_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_beige_rack_natural_r2", OBJECT_ASSET_DIR / "image2assets/beige_rack_v181pilot_l1_v181full_l1_beige_rack_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_block_3cm_blue_natural_r2", OBJECT_ASSET_DIR / "agent_blender/block_3cm_blue_v181pilot_l1_v181full_l1_block_3cm_blue_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_block_3cm_orange_natural_r2", OBJECT_ASSET_DIR / "agent_blender/block_3cm_orange_v181pilot_l1_v181full_l1_block_3cm_orange_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_block_4cm_blue_natural_r2", OBJECT_ASSET_DIR / "agent_blender/block_4cm_blue_v181pilot_l1_v181full_l1_block_4cm_blue_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_block_4cm_orange_natural_r2", OBJECT_ASSET_DIR / "agent_blender/block_4cm_orange_v181pilot_l1_v181full_l1_block_4cm_orange_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_block_4cm_red_natural_r2", OBJECT_ASSET_DIR / "agent_blender/block_4cm_red_v181pilot_l1_v181full_l1_block_4cm_red_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_block_4cm_yellow_natural_r2", OBJECT_ASSET_DIR / "agent_blender/block_4cm_yellow_v181pilot_l1_v181full_l1_block_4cm_yellow_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_blue_bookshelf_natural_r2", OBJECT_ASSET_DIR / "image2assets/blue_bookshelf_v181pilot_l1_v181full_l1_blue_bookshelf_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_blue_bowl_natural_r2", OBJECT_ASSET_DIR / "agent_blender/blue_bowl_v181pilot_l1_v181full_l1_blue_bowl_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_blue_knife_natural_r2", OBJECT_ASSET_DIR / "image2assets/blue_knife_v181pilot_l1_v181full_l1_blue_knife_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_blue_marker_natural_r2", OBJECT_ASSET_DIR / "image2assets/blue_marker_v181pilot_l1_v181full_l1_blue_marker_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_blue_medicine_box_natural_r2", OBJECT_ASSET_DIR / "image2assets/blue_medicine_box_v181pilot_l1_v181full_l1_blue_medicine_box_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_blue_water_bottle_transparent_natural_r2", OBJECT_ASSET_DIR / "agent_blender/blue_water_bottle_transparent_v181pilot_l1_v181full_l1_blue_water_bottle_transparent_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_book_don_quixote_natural_r2", OBJECT_ASSET_DIR / "image2assets/book_don_quixote_v181pilot_l1_v181full_l1_book_don_quixote_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_brown_cleaning_cloth_natural_r2", OBJECT_ASSET_DIR / "deformable/brown_cleaning_cloth_v181pilot_l1_v181full_l1_brown_cleaning_cloth_natural_r2/asset.usda", load_type="deformable"),
    ObjectAsset("v181full_l1_cola_natural_r2", OBJECT_ASSET_DIR / "image2assets/cola_v181pilot_l1_v181full_l1_cola_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_cupboard_natural_r2", OBJECT_ASSET_DIR / "agent_blender/cupboard_v181pilot_l1_v181full_l1_cupboard_natural_r2/asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties(name="hood", joint_names=("hood_hinge",)),)),
    ObjectAsset("v181full_l1_dish_cabinet_natural_r2", OBJECT_ASSET_DIR / "agent_blender/dish_cabinet_v181pilot_l1_v181full_l1_dish_cabinet_natural_r2/asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties(name="doors", joint_names=("left_door_hinge", "right_door_hinge")),)),
    ObjectAsset("v181full_l1_dish_cabinet_sliding_natural_r2", OBJECT_ASSET_DIR / "agent_blender/dish_cabinet_sliding_v181pilot_l1_v181full_l1_dish_cabinet_sliding_natural_r2/asset.usd", load_type="articulation", contact_offset=0.001, rest_offset=0.0, joint_properties=(ArticulationJointProperties(name="slides", joint_names=("left_door_slide", "right_door_slide"), static_friction=0.3, dynamic_friction=0.2, viscous_friction=0.5, damping=2.0, effort_limit_sim=5.0),)),
    ObjectAsset("v181full_l1_double_burner_stove_natural_r2", OBJECT_ASSET_DIR / "agent_blender/double_burner_stove_v181pilot_l1_v181full_l1_double_burner_stove_natural_r2/asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties(name="knobs", joint_names=("left_knob_joint", "right_knob_joint"), static_friction=0.25, dynamic_friction=0.2, viscous_friction=0.04),)),
    ObjectAsset("v181full_l1_double_way_switch_panel_natural_r2", OBJECT_ASSET_DIR / "agent_blender/double_way_switch_panel_v181pilot_l1_v181full_l1_double_way_switch_panel_natural_r2/asset.usd", load_type="articulation", contact_offset=0.001, rest_offset=0.0, joint_pos=(("left_rocker_hinge", 0.2617993878), ("right_rocker_hinge", 0.2617993878)), joint_properties=(ArticulationJointProperties(name="rockers", joint_names=("left_rocker_hinge", "right_rocker_hinge"), static_friction=0.001, dynamic_friction=0.0007, viscous_friction=0.0002, stiffness=0.025, damping=0.0015, effort_limit_sim=0.02, target_position=0.2617993878),), update_fn=object_behaviors.update_rocker_switch, state_factory=object_behaviors.create_rocker_switch_state),
    ObjectAsset("v181full_l1_drawer_natural_r2", OBJECT_ASSET_DIR / "agent_blender/drawer_v181pilot_l1_v181full_l1_drawer_natural_r2/asset.usd", load_type="articulation", joint_properties=(ArticulationJointProperties(name="slides", joint_names=("lower_slide", "middle_slide", "upper_slide"), static_friction=3.0, dynamic_friction=2.0, viscous_friction=0.5),)),
    ObjectAsset("v181full_l1_gray_basket_natural_r2", OBJECT_ASSET_DIR / "image2assets/gray_basket_v181pilot_l1_v181full_l1_gray_basket_natural_r2/asset.usd", scale=(1.5, 1.5, 1.0)),
    ObjectAsset("v181full_l1_gray_bowl_natural_r2", OBJECT_ASSET_DIR / "agent_blender/gray_bowl_v181pilot_l1_v181full_l1_gray_bowl_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_gray_fork_natural_r2", OBJECT_ASSET_DIR / "image2assets/gray_fork_v181pilot_l1_v181full_l1_gray_fork_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_green_bowl_natural_r2", OBJECT_ASSET_DIR / "agent_blender/green_bowl_v181pilot_l1_v181full_l1_green_bowl_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_green_box_natural_r2", OBJECT_ASSET_DIR / "image2assets/green_box_v181pilot_l1_v181full_l1_green_box_natural_r2/asset.usd", scale=(1.365812795, 1.222641546, 1.413900294)),
    ObjectAsset("v181full_l1_green_chips_can_natural_r2", OBJECT_ASSET_DIR / "image2assets/green_chips_can_v181pilot_l1_v181full_l1_green_chips_can_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_green_medicine_box_natural_r2", OBJECT_ASSET_DIR / "image2assets/green_medicine_box_v181pilot_l1_v181full_l1_green_medicine_box_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_green_utility_knife_natural_r2", OBJECT_ASSET_DIR / "image2assets/green_utility_knife_v181pilot_l1_v181full_l1_green_utility_knife_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_long_terry_towel_natural_r2", OBJECT_ASSET_DIR / "deformable/long_terry_towel_v181pilot_l1_v181full_l1_long_terry_towel_natural_r2/asset.usda", load_type="deformable"),
    ObjectAsset("v181full_l1_magic_cube_natural_r2", OBJECT_ASSET_DIR / "agent_blender/magic_cube_v181pilot_l1_v181full_l1_magic_cube_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_mango_natural_r2", OBJECT_ASSET_DIR / "image2assets/mango_v181pilot_l1_v181full_l1_mango_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_marker_black_natural_r2", OBJECT_ASSET_DIR / "image2assets/marker_black_v181pilot_l1_v181full_l1_marker_black_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_paper_tube_natural_r2", OBJECT_ASSET_DIR / "image2assets/paper_tube_v181pilot_l1_v181full_l1_paper_tube_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_pen_holder_natural_r2_finish_r2", OBJECT_ASSET_DIR / "agent_blender/pen_holder_v181pilot_l1_v181full_l1_pen_holder_natural_r2_finish_r2/asset.usd"),
    ObjectAsset("v181full_l1_pink_box_natural_r2", OBJECT_ASSET_DIR / "image2assets/pink_box_v181pilot_l1_v181full_l1_pink_box_natural_r2/asset.usd", scale=(1.396188097, 1.225583992, 1.384811566)),
    ObjectAsset("v181full_l1_pink_cup_natural_r2", OBJECT_ASSET_DIR / "agent_blender/pink_cup_v181pilot_l1_v181full_l1_pink_cup_natural_r2/asset.usd", contact_offset=0.003, rest_offset=0.0, solver_position_iteration_count=32, solver_velocity_iteration_count=8, max_depenetration_velocity=1.0),
    ObjectAsset("v181full_l1_pink_spoon_natural_r2", OBJECT_ASSET_DIR / "image2assets/pink_spoon_v181pilot_l1_v181full_l1_pink_spoon_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_plastic_box_red_natural_r2", OBJECT_ASSET_DIR / "image2assets/plastic_box_red_v181pilot_l1_v181full_l1_plastic_box_red_natural_r2/asset.usd", scale=(1.363670714, 1.235467123, 1.405910581)),
    ObjectAsset("v181full_l1_plastic_fork_blue_natural_r2", OBJECT_ASSET_DIR / "image2assets/plastic_fork_blue_v181pilot_l1_v181full_l1_plastic_fork_blue_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_plastic_knife_gray_natural_r2", OBJECT_ASSET_DIR / "image2assets/plastic_knife_gray_v181pilot_l1_v181full_l1_plastic_knife_gray_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_plastic_knife_green_natural_r2", OBJECT_ASSET_DIR / "image2assets/plastic_knife_green_v181pilot_l1_v181full_l1_plastic_knife_green_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_plastic_mug_natural_r2", OBJECT_ASSET_DIR / "image2assets/plastic_mug_v181pilot_l1_v181full_l1_plastic_mug_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_plastic_spoon_blue_natural_r2", OBJECT_ASSET_DIR / "image2assets/plastic_spoon_blue_v181pilot_l1_v181full_l1_plastic_spoon_blue_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_plate_rack_natural_r2", OBJECT_ASSET_DIR / "agent_blender/plate_rack_wide_slots_v181pilot_l1_v181full_l1_plate_rack_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_poly_mailer_natural_r2", OBJECT_ASSET_DIR / "image2assets/poly_mailer_v181pilot_l1_v181full_l1_poly_mailer_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_purple_box_natural_r2", OBJECT_ASSET_DIR / "image2assets/purple_box_v181pilot_l1_v181full_l1_purple_box_natural_r2/asset.usd", scale=(1.374538669, 1.2329687, 1.398197945)),
    ObjectAsset("v181full_l1_red_biscuit_box_natural_r2", OBJECT_ASSET_DIR / "image2assets/red_biscuit_box_v181pilot_l1_v181full_l1_red_biscuit_box_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_red_marker_natural_r2", OBJECT_ASSET_DIR / "image2assets/red_marker_v181pilot_l1_v181full_l1_red_marker_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_red_water_bottle_transparent_natural_r2", OBJECT_ASSET_DIR / "agent_blender/red_water_bottle_transparent_v181pilot_l1_v181full_l1_red_water_bottle_transparent_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_short_cup_blue_natural_r2", OBJECT_ASSET_DIR / "agent_blender/short_cup_blue_v181pilot_l1_v181full_l1_short_cup_blue_natural_r2/asset.usd", contact_offset=0.003, rest_offset=0.0, linear_damping=1.0, angular_damping=5.0, solver_position_iteration_count=32, solver_velocity_iteration_count=8, max_linear_velocity=1.5, max_angular_velocity=360.0, max_depenetration_velocity=1.0),
    ObjectAsset("v181full_l1_short_plastic_cup_gray_natural_r2", OBJECT_ASSET_DIR / "agent_blender/short_plastic_cup_gray_v181pilot_l1_v181full_l1_short_plastic_cup_gray_natural_r2/asset.usd", contact_offset=0.003, rest_offset=0.0, linear_damping=1.0, angular_damping=5.0, solver_position_iteration_count=32, solver_velocity_iteration_count=8, max_linear_velocity=1.5, max_angular_velocity=360.0, max_depenetration_velocity=1.0),
    ObjectAsset("v181full_l1_short_plastic_cup_yellow_natural_r2", OBJECT_ASSET_DIR / "agent_blender/short_plastic_cup_yellow_v181pilot_l1_v181full_l1_short_plastic_cup_yellow_natural_r2/asset.usd", contact_offset=0.003, rest_offset=0.0, linear_damping=1.0, angular_damping=5.0, solver_position_iteration_count=32, solver_velocity_iteration_count=8, max_linear_velocity=1.5, max_angular_velocity=360.0, max_depenetration_velocity=1.0),
    ObjectAsset("v181full_l1_small_blue_binder_clip_natural_r2", OBJECT_ASSET_DIR / "image2assets/small_blue_binder_clip_v181pilot_l1_v181full_l1_small_blue_binder_clip_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_small_plate_blue_natural_r2", OBJECT_ASSET_DIR / "image2assets/small_plate_blue_v181pilot_l1_v181full_l1_small_plate_blue_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_small_plate_green_natural_r2", OBJECT_ASSET_DIR / "image2assets/small_plate_green_v181pilot_l1_v181full_l1_small_plate_green_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_small_tape_roll_natural_r2", OBJECT_ASSET_DIR / "image2assets/small_tape_roll_v181pilot_l1_v181full_l1_small_tape_roll_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_sprite_natural_r2", OBJECT_ASSET_DIR / "image2assets/sprite_v181pilot_l1_v181full_l1_sprite_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_starfruit_natural_r2", OBJECT_ASSET_DIR / "image2assets/starfruit_v181pilot_l1_v181full_l1_starfruit_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_tall_orange_cup_natural_r2", OBJECT_ASSET_DIR / "agent_blender/tall_orange_cup_v181pilot_l1_v181full_l1_tall_orange_cup_natural_r2/asset.usd", contact_offset=0.003, rest_offset=0.0, solver_position_iteration_count=32, solver_velocity_iteration_count=8, max_depenetration_velocity=1.0),
    ObjectAsset("v181full_l1_white_bowl_natural_r2", OBJECT_ASSET_DIR / "agent_blender/white_bowl_v181pilot_l1_v181full_l1_white_bowl_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_white_cup_natural_r2", OBJECT_ASSET_DIR / "agent_blender/white_cup_v181pilot_l1_v181full_l1_white_cup_natural_r2/asset.usd", contact_offset=0.003, rest_offset=0.0, linear_damping=1.0, angular_damping=5.0, solver_position_iteration_count=32, solver_velocity_iteration_count=8, max_linear_velocity=1.5, max_angular_velocity=360.0, max_depenetration_velocity=1.0),
    ObjectAsset("v181full_l1_wipe_eraser_black_natural_r2", OBJECT_ASSET_DIR / "agent_blender/wipe_eraser_black_v181pilot_l1_v181full_l1_wipe_eraser_black_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_wood_shelf_natural_r2", OBJECT_ASSET_DIR / "agent_blender/wood_shelf_v181pilot_l1_v181full_l1_wood_shelf_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_yellow_basket_natural_r2", OBJECT_ASSET_DIR / "image2assets/yellow_basket_v181pilot_l1_v181full_l1_yellow_basket_natural_r2/asset.usd", scale=(1.5, 1.5, 1.0)),
    ObjectAsset("v181full_l1_yellow_biscuit_box_natural_r2", OBJECT_ASSET_DIR / "image2assets/yellow_biscuit_box_v181pilot_l1_v181full_l1_yellow_biscuit_box_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_yellow_bowl_natural_r2", OBJECT_ASSET_DIR / "agent_blender/yellow_bowl_v181pilot_l1_v181full_l1_yellow_bowl_natural_r2/asset.usd", contact_offset=0.0005, rest_offset=0.0),
    ObjectAsset("v181full_l1_yellow_box_natural_r2", OBJECT_ASSET_DIR / "image2assets/yellow_box_v181pilot_l1_v181full_l1_yellow_box_natural_r2/asset.usd", scale=(1.370923638, 1.214071983, 1.423704987)),
    ObjectAsset("v181full_l1_yellow_chips_can_natural_r2", OBJECT_ASSET_DIR / "image2assets/yellow_chips_can_v181pilot_l1_v181full_l1_yellow_chips_can_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_yellow_plate_natural_r2", OBJECT_ASSET_DIR / "image2assets/yellow_plate_v181pilot_l1_v181full_l1_yellow_plate_natural_r2/asset.usd"),
    ObjectAsset("v181full_l2_beverage_can", OBJECT_ASSET_DIR / "simready/food_beverage_can_b01/asset.usd"),
    ObjectAsset("v181full_l2_beverage_can_variant", OBJECT_ASSET_DIR / "simready/food_beverage_can_c01/asset.usd"),
    ObjectAsset("v181full_l2_drinking_cup_a01_mdl_r22", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l2_drinking_cup_a01_mdl_r22/package/sm_dishware_plastic_cup_a01_01.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l2_five_ridged_fruit_adapt_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l2_five_ridged_fruit_adapt_r1/package/sm_food_produce_mango_b01_01.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l2_open_storage_box_d00820", OBJECT_ASSET_DIR / "palatial/storage_tray_d00820/asset.usd", scale=(0.44026322, 0.44026322, 0.44026322)),
    ObjectAsset("v181full_l2_retractable_utility_knife_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l2_retractable_utility_knife_mdl_r1/package/sm_handTool_knife_retractableBlade_a01_01.usd", load_type="articulation", articulation_root_prim_path="/Geometry/body_01_obj_00", scale=(1, 1, 1), joint_pos=(("joint_blade_01_joint_00", -5.9421458900033e-06), ("joint_button_01_joint_00", 0),)),
    ObjectAsset("v181full_l2_spring_clamp_hull_api_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l2_spring_clamp_hull_api_r1/package/sm_tools_clamp_large_a01_01.usda", load_type="articulation", articulation_root_prim_path="/Geometry/part_clampLeg_02_obj_00", scale=(1, 1, 1), joint_pos=(("joint_part_clampLeg_01_joint_00", 0.0016391365788877), ("joint_part_clampJaw_02_joint_00", 0.0488350428640842), ("joint_part_clampJaw_01_joint_00", 0.0446165762841702),)),
    ObjectAsset("v181full_l2_wooden_toy_cube", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l2_wooden_toy_cube/package/IsaacSim_asset_69f812cbd09344200f08a82f.usd", scale=(0.8, 0.8, 0.8)),
    ObjectAsset("v181full_l3_battery_catalog3108", OBJECT_ASSET_DIR / "simready/power_battery_9v_a01/asset.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l3_bowl_sm_kitchenware_bowl_i01_01", OBJECT_ASSET_DIR / "simready/kitchenware_bowl_i01/asset.usd", scale=(0.637043959562991, 0.637043959562991, 0.637043959562991)),
    ObjectAsset("v181full_l3_box_catalog1378", OBJECT_ASSET_DIR / "simready/cleaning_caddy_a01/asset.usd", scale=(0.65, 0.65, 0.65)),
    ObjectAsset("v181full_l3_box_catalog1378_compact", OBJECT_ASSET_DIR / "simready/cleaning_caddy_a01/asset.usd", scale=(0.45, 0.45, 0.45)),
    ObjectAsset("v181full_l3_clamp_catalog3484_root_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_clamp_catalog3484_root_mdl_r1/package/sm_tool_clamp_c01_01.usd", load_type="articulation", articulation_root_prim_path="/Geometry/body_01_obj_00", scale=(0.8, 0.8, 0.8), joint_pos=(("joint_pres_01_joint_00", 2.69089639459708e-07), ("joint_hande_01_joint_00", 0.000289015879388899),)),
    ObjectAsset("v181full_l3_cup_d00804", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_cup_d00804/package/D00804.usd", scale=(0.756400069531887, 0.756400069531887, 0.756400069531887)),
    ObjectAsset("v181full_l3_drink_catalog1898_mdl_r1_solid_r5", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_drink_catalog1898_mdl_r1_solid_r5/package/asset.usda", scale=(1, 1, 1)),
    ObjectAsset("v181full_l3_fork_catalog378", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_fork_catalog378/package/D00406.usd", scale=(0.6, 0.6, 0.6)),
    ObjectAsset("v181full_l3_fruit_long_catalog2224_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_fruit_long_catalog2224_mdl_r1/package/sm_food_produce_banana_a01_01.usd", scale=(0.85, 0.85, 0.85)),
    ObjectAsset("v181full_l3_knife_sm_kitchenware_knife_x01_01_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_knife_sm_kitchenware_knife_x01_01_mdl_r1/package/sm_kitchenware_knife_x01_01.usd", scale=(0.5418476988263, 0.5418476988263, 0.5418476988263)),
    ObjectAsset("v181full_l3_knife_light_100g", OBJECT_ASSET_DIR / "task_variants/knife_light_100g/asset.usda", scale=(0.5418476988263, 0.5418476988263, 0.5418476988263)),
    ObjectAsset("v181full_l3_mug_catalog2732_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_mug_catalog2732_mdl_r1/package/sm_kitchenware_mug_d01_01.usd", scale=(0.75, 0.75, 0.75)),
    ObjectAsset("v181full_l3_plate_d00885", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_plate_d00885/package/D00885.usd", scale=(0.82207593869377, 0.82207593869377, 0.82207593869377)),
    ObjectAsset("v181full_l3_plate_light_100g", OBJECT_ASSET_DIR / "task_variants/handover_plate_light_100g/asset.usda", scale=(0.82207593869377, 0.82207593869377, 0.82207593869377)),
    ObjectAsset("v181full_l3_rectangular_pen_holder", OBJECT_ASSET_DIR / "simready/stationery_marker_alcohol_box_a01/asset.usd", scale=(1.4, 1.4, 1.4)),
    ObjectAsset("v181full_l3_tape_catalog2890", OBJECT_ASSET_DIR / "simready/misc_tape_refill_a03/asset.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l3_toy_catalog34_wedge", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_toy_catalog34_wedge/package/D00034.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l3_tube_catalog3073_truebend_r2_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_tube_catalog3073_truebend_r2_mdl_r1/package/sm_paper_roll_a01_01.usd", scale=(0.5, 0.5, 0.5)),
    ObjectAsset("v181full_l3_tube_catalog3073_truebend_r2_short_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_tube_catalog3073_truebend_r2_short_mdl_r1/package/sm_paper_roll_a01_01.usd", scale=(0.26, 0.26, 0.26)),
    ObjectAsset("v181full_l3_water_catalog1904_square", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l3_water_catalog1904_square/package/sm_food_beverage_bottledWater_c01_01.usd", load_type="articulation", articulation_root_prim_path="/Geometry/sm_food_beverage_bottledWater_c01_body_obj_00", scale=(1, 1, 1)),
    ObjectAsset("v181full_l4_chalk_stick_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_chalk_stick_mdl_r1/package/sm_stationery_chalk_stick_a01_01.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l4_cube_carton_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_cube_carton_mdl_r1/package/sm_box_cube_a01_01.usd", scale=(0.5202663, 0.5202663, 0.5202663)),
    ObjectAsset("v181full_l4_dish_soap_bottle", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_dish_soap_bottle/package/IsaacSim_asset_6a7d803bb7a9c4204a779a92.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l4_doughnut", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_doughnut/package/IsaacSim_asset_69f23ab159057a93105f4b89.usd", scale=(0.63950807, 0.63950807, 0.63950807)),
    ObjectAsset("v181full_l4_drinking_cup", OBJECT_ASSET_DIR / "simready/kitchenware_cup_a01/asset.usd"),
    ObjectAsset("v181full_l4_fluted_air_filter_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_fluted_air_filter_mdl_r1/package/sm_consumable_air_filter_cylindrical_a01_01.usd", scale=(0.325, 0.325, 0.325)),
    ObjectAsset("v181full_l4_forked_pry_bar_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_forked_pry_bar_mdl_r1/package/sm_handTool_pry_bar_metal_fork_a01_01.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l4_measuring_jug", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_measuring_jug/package/IsaacSim_asset_6a844517a08484187f64dfd4.usd", scale=(0.72604373, 0.72604373, 0.72604373)),
    ObjectAsset("v181full_l4_palette_knife", OBJECT_ASSET_DIR / "simready/paint_supplies_palletknife_a04/asset.usd", scale=(1.02941411965224, 1.02941411965224, 1.02941411965224)),
    ObjectAsset("v181full_l4_pencil_holder", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_pencil_holder/package/D00600.usd", scale=(0.778472611693092, 0.778472611693092, 0.778472611693092)),
    ObjectAsset("v181full_l4_pillar_candle_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_pillar_candle_mdl_r1/package/sm_decor_candle_k01_01.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l4_rectangular_baking_dish", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_rectangular_baking_dish/package/IsaacSim_asset_69f2422b59057a93106021c6.usd", scale=(0.42051587, 0.42051587, 0.42051587)),
    ObjectAsset("v181full_l4_round_cutting_board", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_round_cutting_board/package/D00676.usd", scale=(0.631346197593267, 0.631346197593267, 0.631346197593267)),
    ObjectAsset("v181full_l4_round_fruit_basket", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l4_round_fruit_basket/package/D00323.usd", scale=(0.426961372279375, 0.426961372279375, 0.426961372279375)),
    ObjectAsset("v181full_l5_apple", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l5_apple/package/IsaacSim_asset_69f1f0a059057a931058ba6a.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l5_banana", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l5_banana/package/IsaacSim_asset_69f1ea3e59057a93105854a6.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l5_board", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l5_board/package/D00255.usd", scale=(0.65, 0.65, 0.65)),
    ObjectAsset("v181full_l5_lemon", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l5_lemon/package/IsaacSim_asset_6a6c348ccb2d3efc65b59505.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l5_medicine_mdl_r1", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l5_medicine_mdl_r1/package/sm_medicine_a03_01.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l5_pepper", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l5_pepper/package/IsaacSim_asset_69f1f00f59057a931058ad25.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l5_soap", OBJECT_ASSET_DIR / "simready/cleaning_bar_soap_a01/asset.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l5_sponge", OBJECT_ASSET_DIR / "simready/cleaning_sponge_b01/asset.usd", scale=(1, 1, 1)),
    ObjectAsset("v181full_l5_spoon", OBJECT_ASSET_DIR / "task_variants/m01_m22_workspace_assets/v181full_l5_spoon/package/IsaacSim_asset_69fde40a8102b48e9a345380.usd", scale=(1, 1, 1)),
    ObjectAsset("pilot_m079_l2_subject_mdl_repair_r4", OBJECT_ASSET_DIR / "task_variants/sync_v181/pilot_m079_l2_subject_mdl_repair_r4/package/sm_dishware_plastic_cup_a01_01.usd", scale=(1.0, 1.0, 1.0)),
    ObjectAsset("v181full_l1_apple_natural_r2", OBJECT_ASSET_DIR / "image2assets/apple_v181pilot_l1_v181full_l1_apple_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_banana_natural_r2", OBJECT_ASSET_DIR / "image2assets/banana_v181pilot_l1_v181full_l1_banana_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_basket_natural_r2", OBJECT_ASSET_DIR / "agent_blender/green_basket_v181pilot_l1_v181full_l1_basket_natural_r2/asset.usd", load_type="articulation", joint_pos=(("left_handle_hinge", -1.6580627893946132), ("right_handle_hinge", 1.6580627893946132))),
    ObjectAsset("v181full_l1_blue_medicine_box_16f04bfea2_natural_r2", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l1_blue_medicine_box_16f04bfea2_natural_r2/package/blue_medicine_box.usda"),
    ObjectAsset("v181full_l1_gray_spoon_natural_r2", OBJECT_ASSET_DIR / "image2assets/gray_spoon_v181pilot_l1_v181full_l1_gray_spoon_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_green_spoon_natural_r2", OBJECT_ASSET_DIR / "image2assets/green_spoon_v181pilot_l1_v181full_l1_green_spoon_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_pink_bowl_natural_r2", OBJECT_ASSET_DIR / "agent_blender/pink_bowl_v181pilot_l1_v181full_l1_pink_bowl_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_pink_knife_natural_r2", OBJECT_ASSET_DIR / "image2assets/pink_knife_v181pilot_l1_v181full_l1_pink_knife_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_red_marker_14fdbf2a77_natural_r2", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l1_red_marker_14fdbf2a77_natural_r2/package/asset.usdc"),
    ObjectAsset("v181full_l1_spray_bottle_natural_r2", OBJECT_ASSET_DIR / "image2assets/spray_bottle_v181pilot_l1_v181full_l1_spray_bottle_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_storage_rack_natural_r2", OBJECT_ASSET_DIR / "image2assets/storage_rack_v181pilot_l1_v181full_l1_storage_rack_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_yellow_bowl_stack_original_contacts_natural_r2", OBJECT_ASSET_DIR / "task_variants/stack_298_original_contacts/yellow_bowl_v181pilot_l1_v181full_l1_yellow_bowl_stack_original_contacts_natural_r2/asset.usd"),
    ObjectAsset("v181full_l1_yellow_knife_natural_r2", OBJECT_ASSET_DIR / "image2assets/yellow_knife_v181pilot_l1_v181full_l1_yellow_knife_natural_r2/asset.usd"),
    ObjectAsset("v181full_l2_sample_pouch_frame_r37_mdl_r1", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l2_sample_pouch_frame_r37_mdl_r1/package/asset.usda", scale=(1.0, 1.0, 1.0)),
    ObjectAsset("v181full_l3_fruit_long_catalog2224_resume24_capacity_r1", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l3_fruit_long_catalog2224_resume24_capacity_r1/package/sm_food_produce_banana_a01_01.usd", scale=(0.85, 0.85, 0.85)),
    ObjectAsset("v181full_l3_fruit_round_catalog2196_resume24_capacity_r1", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l3_fruit_round_catalog2196_resume24_capacity_r1/package/sm_food_produce_apple_b01_01.usd", scale=(1.0, 1.0, 1.0)),
    ObjectAsset("v181full_l3_plate_d00885_resume24_capacity_r1", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l3_plate_d00885_resume24_capacity_r1/package/D00885.usd", scale=(1.2, 1.2, 1.2)),
    ObjectAsset("v181full_l3_pump_sprayer_catalog496", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l3_pump_sprayer_catalog496/package/D00526.usd", load_type="articulation", articulation_root_prim_path="/body", scale=(1.0, 1.0, 1.0)),
    ObjectAsset("v181full_l4_air_fryer_drawer", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l4_air_fryer_drawer/package/IsaacSim_asset_D00437.usd", load_type="articulation", articulation_root_prim_path="/part_00", scale=(1.0, 1.0, 1.0)),
    ObjectAsset("v181full_l4_household_basket_native_resourcing_r1", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l4_household_basket_native_resourcing_r1/package/IsaacSim_asset_69f1eeef59057a931058926b.usd", scale=(1.0, 1.0, 1.0)),
    ObjectAsset("v181full_l5_basket", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l5_basket/package/D00536.usd", scale=(0.7, 0.7, 0.7)),
    ObjectAsset("v181full_l5_cake_stand", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l5_cake_stand/package/IsaacSim_asset_69f1fe5f59057a93105a0077.usd", scale=(1.0, 1.0, 1.0)),
    ObjectAsset("v181full_l5_crate", OBJECT_ASSET_DIR / "task_variants/sync_v181/v181full_l5_crate/package/IsaacSim_asset_6a706671cb2d3efc65e76b7c.usd", scale=(0.6, 0.6, 0.6)),
    ObjectAsset("v181full_l5_mallet_light_100g", OBJECT_ASSET_DIR / "task_variants/handover_mallet_light_100g/asset.usda", scale=(0.4821245252131736, 0.4821245252131736, 0.4821245252131736)),
)
# fmt: on


class ObjectRegistry:
    """Registry of packaged scene assets, keyed by stable asset ID."""

    def __init__(self) -> None:
        self._objects = self._load()

    @staticmethod
    def _load() -> dict[str, ObjectAsset]:
        objects: dict[str, ObjectAsset] = {}
        for asset in _REGISTERED_OBJECTS:
            if ASSET_ID_PATTERN.fullmatch(asset.asset_id) is None:
                raise ValueError(
                    f"Invalid object asset id {asset.asset_id!r}; expected lowercase snake_case"
                )
            if asset.asset_id in objects:
                raise ValueError(f"Duplicate object asset id {asset.asset_id!r}")
            if asset.load_type not in ("rigid", "articulation", "deformable"):
                raise ValueError(
                    f"Unsupported load type for {asset.asset_id!r}: {asset.load_type!r}"
                )
            if asset.load_type != "articulation" and asset.joint_properties:
                raise ValueError(
                    f"Non-articulated object {asset.asset_id!r} cannot define joint properties"
                )
            property_names = [properties.name for properties in asset.joint_properties]
            joint_names = [
                joint_name
                for properties in asset.joint_properties
                for joint_name in properties.joint_names
            ]
            if len(property_names) != len(set(property_names)):
                raise ValueError(f"Object {asset.asset_id!r} has duplicate joint property names")
            if len(joint_names) != len(set(joint_names)):
                raise ValueError(f"Object {asset.asset_id!r} has overlapping joint properties")
            if any(
                not properties.joint_names
                or properties.static_friction < 0.0
                or properties.dynamic_friction < 0.0
                or properties.viscous_friction < 0.0
                for properties in asset.joint_properties
            ):
                raise ValueError(f"Object {asset.asset_id!r} has invalid passive joint properties")
            if asset.update_fn is not None and not callable(asset.update_fn):
                raise ValueError(f"Object update function for {asset.asset_id!r} is not callable")
            if asset.state_factory is not None and (
                not callable(asset.state_factory) or asset.update_fn is None
            ):
                raise ValueError(
                    f"Object {asset.asset_id!r} needs a callable state factory and update"
                )
            for properties in asset.joint_properties:
                if (
                    not math.isfinite(properties.stiffness)
                    or properties.stiffness < 0
                    or not math.isfinite(properties.damping)
                    or properties.damping < 0
                    or not math.isfinite(properties.target_position)
                    or (
                        properties.effort_limit_sim is not None
                        and (
                            not math.isfinite(properties.effort_limit_sim)
                            or properties.effort_limit_sim <= 0
                        )
                    )
                    or (
                        (properties.stiffness > 0 or properties.damping > 0)
                        and properties.effort_limit_sim is None
                    )
                ):
                    raise ValueError(
                        f"Object {asset.asset_id!r} has invalid joint drive properties"
                    )
            objects[asset.asset_id] = asset

        if not objects:
            raise RuntimeError(f"No object assets registered under {OBJECT_ASSET_DIR}")
        return objects

    def get(self, asset_id: str) -> ObjectAsset:
        """Look up metadata without opening the USD files of unrelated scenes."""
        if asset_id not in self._objects:
            raise ValueError(f"Unknown object {asset_id!r}; choose from {sorted(self._objects)}")
        return self._objects[asset_id]

    def require_file(self, asset_id: str) -> ObjectAsset:
        """Verify a selected object's registered USD before constructing the scene."""
        asset = self.get(asset_id)
        if asset.usd_path.is_symlink() or not asset.usd_path.is_file():
            raise FileNotFoundError(
                f"Object asset {asset_id!r} must contain a regular file: {asset.usd_path}"
            )
        return asset

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered asset IDs in declaration order."""
        return tuple(self._objects)


OBJECTS = ObjectRegistry()


__all__ = [
    "ArticulationJointProperties",
    "AssetLoadType",
    "OBJECTS",
    "ObjectAsset",
    "ObjectRegistry",
]
