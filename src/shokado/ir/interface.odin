package ir

Capability :: enum u8 {
	Int8, Int16, Int64, Float16, Float64,
	Storage_8_Bit, Storage_16_Bit, Uniform_8_Bit, Uniform_16_Bit,
	Push_Constant_8_Bit, Push_Constant_16_Bit,
	Scalar_Block_Layout, Uniform_Buffer_Std430, Local_Size_Id,
	Subgroup_Basic, Subgroup_Vote, Subgroup_Arithmetic, Subgroup_Ballot,
	Subgroup_Shuffle, Subgroup_Shuffle_Relative, Subgroup_Clustered, Subgroup_Quad,
	Subgroup_Extended_Types, Subgroup_Rotate, Derivatives_In_Compute,
	Storage_Image_Extended_Formats, Storage_Image_Read_Without_Format,
	Storage_Image_Write_Without_Format, Sparse_Residency,
	Atomic_Int64, Atomic_Float_Add, Atomic_Float_Min_Max,
	Descriptor_Indexing, Demote_To_Helper,
}
Capability_Set :: bit_set[Capability; u64]

Interface_Resource :: struct {
	global: Global_Id,
	name: Name_Id,
	type: Type_Id,
	space: Address_Space,
	access: Access_Mode,
	set, binding: u32,
	layout: Layout_Rule,
}
Push_Member :: struct {
	global: Global_Id,
	name: Name_Id,
	type: Type_Id,
	original_offset: u64,
	remapped_index: u32,
}
Interface_Spec_Constant :: struct {
	id: Spec_Const_Id,
	constant_id: u32,
	name: Name_Id,
	type: Type_Id,
	default_value: Const_Id,
}
Workgroup_Var :: struct {
	global: Global_Id,
	name: Name_Id,
	type: Type_Id,
	bytes, alignment: u64,
	zero_init: bool,
}
Interface_Builtin :: struct {kind: Context_Kind, type: Type_Id}

// Authoritative reflection for a specialized entry point. Names and types
// refer to the specialized module. Slices borrow the reflection producer's storage.
Entry_Interface :: struct {
	entry_name, export_name: Name_Id,
	stage: Stage,
	local_size: Local_Size,
	shared_memory_bytes: u64,
	resources: []Interface_Resource,
	push_members: []Push_Member,
	spec_constants: []Interface_Spec_Constant,
	workgroup_vars: []Workgroup_Var,
	builtins: []Interface_Builtin,
	required_caps: Capability_Set,
}
