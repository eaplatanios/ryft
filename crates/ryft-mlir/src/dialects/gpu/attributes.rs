use ryft_xla_sys::bindings::{
    MlirAttribute, mlirAttributeIsAGPUObjectAttr, mlirGPUObjectAttrGet, mlirGPUObjectAttrGetFormat,
    mlirGPUObjectAttrGetKernels, mlirGPUObjectAttrGetObject, mlirGPUObjectAttrGetProperties,
    mlirGPUObjectAttrGetTarget, mlirGPUObjectAttrGetWithKernels, mlirGPUObjectAttrHasKernels,
    mlirGPUObjectAttrHasProperties,
};
use ryft_xla_sys::mlir::dialects::gpu::{
    MlirGpuEnumAttribute, MlirGpuMappingAttribute, mlirAttributeIsAGpuEnumAttr, mlirAttributeIsAGpuKernelMetadataAttr,
    mlirAttributeIsAGpuKernelTableAttr, mlirAttributeIsAGpuMappingAttr, mlirAttributeIsAGpuMappingMaskAttr,
    mlirAttributeIsAGpuMemorySpaceMappingAttr, mlirAttributeIsAGpuParallelLoopDimMappingAttr,
    mlirAttributeIsAGpuSelectObjectAttr, mlirGpuEnumAttrGet, mlirGpuEnumAttrGetValue, mlirGpuKernelMetadataAttrGet,
    mlirGpuKernelTableAttrGet, mlirGpuMappingAttrGet, mlirGpuMappingAttrGetValue, mlirGpuMappingMaskAttrGet,
    mlirGpuMappingMaskAttrGetMask, mlirGpuMemorySpaceMappingAttrGet, mlirGpuMemorySpaceMappingAttrGetAddressSpace,
    mlirGpuParallelLoopDimMappingAttrGet, mlirGpuParallelLoopDimMappingAttrGetBound,
    mlirGpuParallelLoopDimMappingAttrGetMap, mlirGpuParallelLoopDimMappingAttrGetProcessor, mlirGpuSelectObjectAttrGet,
    mlirGpuSelectObjectAttrGetPriority, mlirGpuSelectObjectAttrGetTarget, mlirGpuSelectObjectAttrGetWithPriority,
};

use crate::{
    AffineMap, ArrayAttributeRef, Attribute, AttributeRef, Context, DialectHandle, DictionaryAttributeRef, Error,
    FunctionTypeRef, StringRef, Type, mlir_subtype_trait_impls,
};

/// GPU compilation object format.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ObjectFormat {
    /// Generic target-dependent offload object.
    Offload = 1,

    /// GPU assembly object.
    Assembly = 2,

    /// Single-architecture GPU executable object.
    Binary = 3,

    /// Multi-architecture GPU fat binary object.
    FatBinary = 4,
}

impl ObjectFormat {
    /// Returns the MLIR spelling used in `#gpu.object` attributes.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Offload => "offload",
            Self::Assembly => "assembly",
            Self::Binary => "bin",
            Self::FatBinary => "fatbin",
        }
    }

    /// Constructs an [`ObjectFormat`] from the integer value used by the MLIR C API.
    pub fn from_c_api(value: u32) -> Result<Self, Error> {
        match value {
            1 => Ok(Self::Offload),
            2 => Ok(Self::Assembly),
            3 => Ok(Self::Binary),
            4 => Ok(Self::FatBinary),
            _ => Err(Error::invalid_argument("invalid MLIR GPU object format value")),
        }
    }
}

/// GPU object [`Attribute`] containing a target, a serialized object payload, optional properties, and optional kernel
/// metadata. The target attribute is expected by MLIR to implement or promise the GPU target attribute interface. The
/// C API exposes the object attribute directly, so this wrapper preserves the raw MLIR behavior and leaves semantic
/// validation to MLIR verification.
///
/// Refer to the [official MLIR GPU dialect documentation](https://mlir.llvm.org/docs/Dialects/GPU/#gpuobjectattr)
/// for more information.
#[derive(Copy, Clone)]
pub struct ObjectAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> ObjectAttributeRef<'c, 't> {
    /// Returns the GPU target attribute.
    pub fn target(&self) -> Result<AttributeRef<'c, 't>, Error> {
        unsafe {
            AttributeRef::from_c_api(mlirGPUObjectAttrGetTarget(self.handle), self.context)
                .map_err(|_| Error::invalid_argument("invalid `target` field in `#gpu.object` attribute"))
        }
    }

    /// Returns the object format.
    pub fn format(&self) -> Result<ObjectFormat, Error> {
        ObjectFormat::from_c_api(unsafe { mlirGPUObjectAttrGetFormat(self.handle) })
            .map_err(|_| Error::invalid_argument("invalid GPU object format"))
    }

    /// Returns the serialized object payload.
    pub fn object(&self) -> StringRef<'c> {
        unsafe { StringRef::from_c_api(mlirGPUObjectAttrGetObject(self.handle)) }
    }

    /// Returns the optional properties dictionary.
    pub fn properties(&self) -> Result<Option<AttributeRef<'c, 't>>, Error> {
        if unsafe { mlirGPUObjectAttrHasProperties(self.handle) } {
            unsafe { AttributeRef::from_c_api(mlirGPUObjectAttrGetProperties(self.handle), self.context).map(Some) }
        } else {
            Ok(None)
        }
    }

    /// Returns the optional kernel table attribute.
    pub fn kernels(&self) -> Result<Option<AttributeRef<'c, 't>>, Error> {
        if unsafe { mlirGPUObjectAttrHasKernels(self.handle) } {
            unsafe { AttributeRef::from_c_api(mlirGPUObjectAttrGetKernels(self.handle), self.context).map(Some) }
        } else {
            Ok(None)
        }
    }
}

impl<'c, 't> Attribute<'c, 't> for ObjectAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if !handle.ptr.is_null() && unsafe { mlirAttributeIsAGPUObjectAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected MLIR attribute handle"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(ObjectAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

/// GPU [`Attribute`] for storing metadata related to a compiled kernel.
///
/// Refer to the [MLIR docs] for more information.
///
/// [MLIR docs]: https://mlir.llvm.org/docs/Dialects/GPU/#gpukernelmetadataattr
#[derive(Copy, Clone)]
pub struct KernelMetadataAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> Attribute<'c, 't> for KernelMetadataAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if handle.ptr.is_null() {
            return Err(Error::internal("expected non-null MLIR attribute handle"));
        }
        if unsafe { mlirAttributeIsAGpuKernelMetadataAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected MLIR attribute handle"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(KernelMetadataAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

/// GPU [`Attribute`] representing a table of [`KernelMetadataAttributeRef`] values.
///
/// Refer to the [official MLIR GPU dialect documentation](https://mlir.llvm.org/docs/Dialects/GPU/#gpukerneltableattr)
/// for more information.
#[derive(Copy, Clone)]
pub struct KernelTableAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> Attribute<'c, 't> for KernelTableAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if handle.ptr.is_null() {
            return Err(Error::internal("expected non-null MLIR attribute handle"));
        }
        if unsafe { mlirAttributeIsAGpuKernelTableAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected MLIR attribute handle"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(KernelTableAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

/// GPU offloading handler [`Attribute`] that selects one GPU object for embedding.
///
/// Refer to the [official MLIR GPU dialect documentation](https://mlir.llvm.org/docs/Dialects/GPU/#gpuselectobjectattr)
/// for more information.
#[derive(Copy, Clone)]
pub struct SelectObjectAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> SelectObjectAttributeRef<'c, 't> {
    /// Returns the object index or GPU target selected for embedding. An absent selector picks the first object.
    pub fn target(&self) -> Result<Option<AttributeRef<'c, 't>>, Error> {
        let handle = unsafe { mlirGpuSelectObjectAttrGetTarget(self.handle) };
        if handle.ptr.is_null() {
            Ok(None)
        } else {
            unsafe { AttributeRef::from_c_api(handle, self.context).map(Some) }
        }
    }

    /// Returns the priority of the global constructor and destructor that load and unload the GPU object.
    pub fn priority(&self) -> u16 {
        unsafe { mlirGpuSelectObjectAttrGetPriority(self.handle) }
    }
}

impl<'c, 't> Attribute<'c, 't> for SelectObjectAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if handle.ptr.is_null() {
            return Err(Error::internal("expected non-null MLIR attribute handle"));
        }
        if unsafe { mlirAttributeIsAGpuSelectObjectAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected MLIR attribute handle"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(SelectObjectAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

macro_rules! gpu_enum_attribute {
    (
        enum_name = $enum_name:ident,
        attribute_name = $attribute_name:ident,
        context_method = $context_method:ident,
        ffi_kind = $ffi_kind:path,
        mnemonic = $mnemonic:literal,
        description = $description:literal,
        variants = { $($variant:ident => $value:literal),+ $(,)* } $(,)*
    ) => {
        #[doc = "GPU "]
        #[doc = $description]
        #[doc = "."]
        #[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
        pub enum $enum_name {
            $($variant,)+
        }

        impl $enum_name {
            /// Returns the MLIR spelling of this enum value.
            pub fn as_str(&self) -> &'static str {
                match self {
                    $(Self::$variant => $value,)+
                }
            }

            /// Parses the MLIR spelling of this enum value.
            #[allow(clippy::should_implement_trait)]
            pub fn from_str(value: &str) -> Option<Self> {
                match value {
                    $($value => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }

        #[doc = "GPU "]
        #[doc = $description]
        #[doc = " [`Attribute`]."]
        #[derive(Copy, Clone)]
        pub struct $attribute_name<'c, 't> {
            /// Handle that represents this [`Attribute`] in the MLIR C API.
            handle: MlirAttribute,

            /// [`Context`] that owns this [`Attribute`].
            context: &'c Context<'t>,
        }

        impl<'c, 't> $attribute_name<'c, 't> {
            /// Returns the enum value stored in this attribute.
            pub fn value(&self) -> Result<$enum_name, Error> {
                let value = unsafe { StringRef::from_c_api(mlirGpuEnumAttrGetValue(self.handle, $ffi_kind)) };
                value
                    .as_str()
                    .ok()
                    .and_then($enum_name::from_str)
                    .ok_or_else(|| Error::invalid_argument(concat!("invalid `#gpu.", $mnemonic, "` attribute")))
            }
        }

        impl<'c, 't> Attribute<'c, 't> for $attribute_name<'c, 't> {
            unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
                if handle.ptr.is_null() {
                    return Err(Error::internal("expected non-null MLIR attribute handle"));
                }
                if unsafe { mlirAttributeIsAGpuEnumAttr(handle, $ffi_kind) } {
                    Ok(Self { handle, context })
                } else {
                    Err(Error::invalid_argument("expected MLIR attribute handle"))
                }
            }

            unsafe fn to_c_api(&self) -> MlirAttribute {
                self.handle
            }

            fn context(&self) -> &'c Context<'t> {
                self.context
            }
        }

        mlir_subtype_trait_impls!($attribute_name<'c, 't> as Attribute, mlir_type = Attribute);

        impl<'t> Context<'t> {
            #[doc = "Creates a GPU "]
            #[doc = $description]
            #[doc = " attribute owned by this [`Context`]."]
            pub fn $context_method<'c>(&'c self, value: $enum_name) -> Result<$attribute_name<'c, 't>, Error> {
                self.load_dialect(DialectHandle::gpu()?)?;
                let value = StringRef::from(value.as_str());
                unsafe {
                    $attribute_name::from_c_api(
                        mlirGpuEnumAttrGet(*self.handle.borrow_mut(), $ffi_kind, value.to_c_api()),
                        self,
                    )
                    .map_err(|_| Error::invalid_argument(concat!("invalid arguments to `Context::", stringify!($context_method), "`")))
                }
            }
        }
    };
}

gpu_enum_attribute!(
    enum_name = AddressSpace,
    attribute_name = AddressSpaceAttributeRef,
    context_method = gpu_address_space_attribute,
    ffi_kind = MlirGpuEnumAttribute::RYFT_MLIR_GPU_ENUM_ATTRIBUTE_ADDRESS_SPACE,
    mnemonic = "address_space",
    description = "address space",
    variants = {
        Global => "global",
        Workgroup => "workgroup",
        Private => "private",
        Constant => "constant",
    },
);

gpu_enum_attribute!(
    enum_name = Dimension,
    attribute_name = DimensionAttributeRef,
    context_method = gpu_dimension_attribute,
    ffi_kind = MlirGpuEnumAttribute::RYFT_MLIR_GPU_ENUM_ATTRIBUTE_DIMENSION,
    mnemonic = "dim",
    description = "dimension",
    variants = {
        X => "x",
        Y => "y",
        Z => "z",
    },
);

gpu_enum_attribute!(
    enum_name = AllReduceOperationKind,
    attribute_name = AllReduceOperationKindAttributeRef,
    context_method = gpu_all_reduce_operation_kind_attribute,
    ffi_kind = MlirGpuEnumAttribute::RYFT_MLIR_GPU_ENUM_ATTRIBUTE_ALL_REDUCE_OPERATION_KIND,
    mnemonic = "all_reduce_op",
    description = "all-reduce operation kind",
    variants = {
        Add => "add",
        Multiply => "mul",
        MinimumUnsignedInteger => "minui",
        MinimumSignedInteger => "minsi",
        MinimumNumberFloat => "minnumf",
        MaximumUnsignedInteger => "maxui",
        MaximumSignedInteger => "maxsi",
        MaximumNumberFloat => "maxnumf",
        And => "and",
        Or => "or",
        Xor => "xor",
        MinimumFloat => "minimumf",
        MaximumFloat => "maximumf",
    },
);

gpu_enum_attribute!(
    enum_name = ShuffleMode,
    attribute_name = ShuffleModeAttributeRef,
    context_method = gpu_shuffle_mode_attribute,
    ffi_kind = MlirGpuEnumAttribute::RYFT_MLIR_GPU_ENUM_ATTRIBUTE_SHUFFLE_MODE,
    mnemonic = "shuffle_mode",
    description = "shuffle mode",
    variants = {
        Xor => "xor",
        Down => "down",
        Up => "up",
        Index => "idx",
    },
);

gpu_enum_attribute!(
    enum_name = MmaElementwiseOperation,
    attribute_name = MmaElementwiseOperationAttributeRef,
    context_method = gpu_mma_elementwise_operation_attribute,
    ffi_kind = MlirGpuEnumAttribute::RYFT_MLIR_GPU_ENUM_ATTRIBUTE_MMA_ELEMENTWISE_OPERATION,
    mnemonic = "mma_element_wise",
    description = "MMA elementwise operation",
    variants = {
        AddFloat => "addf",
        MultiplyFloat => "mulf",
        SubtractFloat => "subf",
        MaximumFloat => "maxf",
        MinimumFloat => "minf",
        DivideFloat => "divf",
        AddInteger => "addi",
        MultiplyInteger => "muli",
        SubtractInteger => "subi",
        DivideSignedInteger => "divs",
        DivideUnsignedInteger => "divu",
        NegateFloat => "negatef",
        NegateSignedInteger => "negates",
        ExtendFloat => "extf",
        TruncateFloat => "truncf",
    },
);

gpu_enum_attribute!(
    enum_name = Prune2To4SparseMatrixFlag,
    attribute_name = Prune2To4SparseMatrixFlagAttributeRef,
    context_method = gpu_prune_2_to_4_sparse_matrix_flag_attribute,
    ffi_kind = MlirGpuEnumAttribute::RYFT_MLIR_GPU_ENUM_ATTRIBUTE_PRUNE_2_TO_4_SPARSE_MATRIX_FLAG,
    mnemonic = "prune_2to4_spmat_flag",
    description = "2-to-4 sparse matrix pruning flag",
    variants = {
        None => "NONE",
        PruneOnly => "PRUNE_ONLY",
        PruneAndCheck => "PRUNE_AND_CHECK",
    },
);

gpu_enum_attribute!(
    enum_name = MatrixTransposeMode,
    attribute_name = MatrixTransposeModeAttributeRef,
    context_method = gpu_matrix_transpose_mode_attribute,
    ffi_kind = MlirGpuEnumAttribute::RYFT_MLIR_GPU_ENUM_ATTRIBUTE_MATRIX_TRANSPOSE_MODE,
    mnemonic = "mat_transpose_mode",
    description = "matrix transpose mode",
    variants = {
        NonTranspose => "NON_TRANSPOSE",
        Transpose => "TRANSPOSE",
        ConjugateTranspose => "CONJUGATE_TRANSPOSE",
    },
);

gpu_enum_attribute!(
    enum_name = SpGemmWorkKind,
    attribute_name = SpGemmWorkKindAttributeRef,
    context_method = gpu_sp_gemm_work_kind_attribute,
    ffi_kind = MlirGpuEnumAttribute::RYFT_MLIR_GPU_ENUM_ATTRIBUTE_SP_GEMM_WORK_KIND,
    mnemonic = "spgemm_work_estimation_or_compute_kind",
    description = "SpGEMM work kind",
    variants = {
        WorkEstimation => "WORK_ESTIMATION",
        Compute => "COMPUTE",
    },
);

gpu_enum_attribute!(
    enum_name = BroadcastType,
    attribute_name = BroadcastTypeAttributeRef,
    context_method = gpu_broadcast_type_attribute,
    ffi_kind = MlirGpuEnumAttribute::RYFT_MLIR_GPU_ENUM_ATTRIBUTE_BROADCAST_TYPE,
    mnemonic = "broadcast",
    description = "subgroup broadcast type",
    variants = {
        FirstActiveLane => "first_active_lane",
        SpecificLane => "specific_lane",
    },
);

/// Mapping identifier for GPU device mapping attributes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MappingId {
    /// X dimension in 3D mapping mode.
    DimensionX,

    /// Y dimension in 3D mapping mode.
    DimensionY,

    /// Z dimension in 3D mapping mode.
    DimensionZ,

    /// First dimension in linear mapping mode.
    LinearDimension0,

    /// Second dimension in linear mapping mode.
    LinearDimension1,

    /// Third dimension in linear mapping mode.
    LinearDimension2,

    /// Fourth dimension in linear mapping mode.
    LinearDimension3,

    /// Fifth dimension in linear mapping mode.
    LinearDimension4,

    /// Sixth dimension in linear mapping mode.
    LinearDimension5,

    /// Seventh dimension in linear mapping mode.
    LinearDimension6,

    /// Eighth dimension in linear mapping mode.
    LinearDimension7,

    /// Ninth dimension in linear mapping mode.
    LinearDimension8,

    /// Tenth dimension in linear mapping mode.
    LinearDimension9,
}

impl MappingId {
    /// Returns the MLIR spelling of this mapping identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DimensionX => "x",
            Self::DimensionY => "y",
            Self::DimensionZ => "z",
            Self::LinearDimension0 => "linear_dim_0",
            Self::LinearDimension1 => "linear_dim_1",
            Self::LinearDimension2 => "linear_dim_2",
            Self::LinearDimension3 => "linear_dim_3",
            Self::LinearDimension4 => "linear_dim_4",
            Self::LinearDimension5 => "linear_dim_5",
            Self::LinearDimension6 => "linear_dim_6",
            Self::LinearDimension7 => "linear_dim_7",
            Self::LinearDimension8 => "linear_dim_8",
            Self::LinearDimension9 => "linear_dim_9",
        }
    }

    /// Parses the MLIR spelling of this mapping identifier.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "x" => Some(Self::DimensionX),
            "y" => Some(Self::DimensionY),
            "z" => Some(Self::DimensionZ),
            "linear_dim_0" => Some(Self::LinearDimension0),
            "linear_dim_1" => Some(Self::LinearDimension1),
            "linear_dim_2" => Some(Self::LinearDimension2),
            "linear_dim_3" => Some(Self::LinearDimension3),
            "linear_dim_4" => Some(Self::LinearDimension4),
            "linear_dim_5" => Some(Self::LinearDimension5),
            "linear_dim_6" => Some(Self::LinearDimension6),
            "linear_dim_7" => Some(Self::LinearDimension7),
            "linear_dim_8" => Some(Self::LinearDimension8),
            "linear_dim_9" => Some(Self::LinearDimension9),
            _ => None,
        }
    }
}

macro_rules! gpu_mapping_id_attribute {
    ($attribute_name:ident, $context_method:ident, $ffi_kind:path, $mnemonic:literal, $description:literal $(,)*) => {
        #[doc = "GPU "]
        #[doc = $description]
        #[doc = " device mapping [`Attribute`]."]
        #[derive(Copy, Clone)]
        pub struct $attribute_name<'c, 't> {
            /// Handle that represents this [`Attribute`] in the MLIR C API.
            handle: MlirAttribute,

            /// [`Context`] that owns this [`Attribute`].
            context: &'c Context<'t>,
        }

        impl<'c, 't> $attribute_name<'c, 't> {
            /// Returns the mapping identifier stored in this attribute.
            pub fn value(&self) -> Result<MappingId, Error> {
                let value = unsafe { StringRef::from_c_api(mlirGpuMappingAttrGetValue(self.handle, $ffi_kind)) };
                value
                    .as_str()
                    .ok()
                    .and_then(MappingId::from_str)
                    .ok_or_else(|| Error::invalid_argument(concat!("invalid `#gpu.", $mnemonic, "` attribute")))
            }
        }

        impl<'c, 't> Attribute<'c, 't> for $attribute_name<'c, 't> {
            unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
                if handle.ptr.is_null() {
                    return Err(Error::internal("expected non-null MLIR attribute handle"));
                }
                if unsafe { mlirAttributeIsAGpuMappingAttr(handle, $ffi_kind) } {
                    Ok(Self { handle, context })
                } else {
                    Err(Error::invalid_argument("expected MLIR attribute handle"))
                }
            }

            unsafe fn to_c_api(&self) -> MlirAttribute {
                self.handle
            }

            fn context(&self) -> &'c Context<'t> {
                self.context
            }
        }

        mlir_subtype_trait_impls!($attribute_name<'c, 't> as Attribute, mlir_type = Attribute);

        impl<'t> Context<'t> {
            #[doc = "Creates a GPU "]
            #[doc = $description]
            #[doc = " device mapping attribute owned by this [`Context`]."]
            pub fn $context_method<'c>(&'c self, value: MappingId) -> Result<$attribute_name<'c, 't>, Error> {
                self.load_dialect(DialectHandle::gpu()?)?;
                let value = StringRef::from(value.as_str());
                unsafe {
                    $attribute_name::from_c_api(
                        mlirGpuMappingAttrGet(*self.handle.borrow_mut(), $ffi_kind, value.to_c_api()),
                        self,
                    )
                    .map_err(|_| Error::invalid_argument(concat!("invalid arguments to `Context::", stringify!($context_method), "`")))
                }
            }
        }
    };
}

gpu_mapping_id_attribute!(
    BlockMappingAttributeRef,
    gpu_block_mapping_attribute,
    MlirGpuMappingAttribute::RYFT_MLIR_GPU_MAPPING_ATTRIBUTE_BLOCK,
    "block",
    "block",
);

gpu_mapping_id_attribute!(
    WarpgroupMappingAttributeRef,
    gpu_warpgroup_mapping_attribute,
    MlirGpuMappingAttribute::RYFT_MLIR_GPU_MAPPING_ATTRIBUTE_WARPGROUP,
    "warpgroup",
    "warpgroup",
);

gpu_mapping_id_attribute!(
    WarpMappingAttributeRef,
    gpu_warp_mapping_attribute,
    MlirGpuMappingAttribute::RYFT_MLIR_GPU_MAPPING_ATTRIBUTE_WARP,
    "warp",
    "warp",
);

gpu_mapping_id_attribute!(
    ThreadMappingAttributeRef,
    gpu_thread_mapping_attribute,
    MlirGpuMappingAttribute::RYFT_MLIR_GPU_MAPPING_ATTRIBUTE_THREAD,
    "thread",
    "thread",
);

gpu_mapping_id_attribute!(
    LaneMappingAttributeRef,
    gpu_lane_mapping_attribute,
    MlirGpuMappingAttribute::RYFT_MLIR_GPU_MAPPING_ATTRIBUTE_LANE,
    "lane",
    "lane",
);

/// GPU mapping mask [`Attribute`].
#[derive(Copy, Clone)]
pub struct MappingMaskAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> MappingMaskAttributeRef<'c, 't> {
    /// Returns the active processing-unit bit mask.
    pub fn mask(&self) -> u64 {
        unsafe { mlirGpuMappingMaskAttrGetMask(self.handle) }
    }
}

impl<'c, 't> Attribute<'c, 't> for MappingMaskAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if handle.ptr.is_null() {
            return Err(Error::internal("expected non-null MLIR attribute handle"));
        }
        if unsafe { mlirAttributeIsAGpuMappingMaskAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected MLIR attribute handle"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(MappingMaskAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

/// GPU memory-space mapping [`Attribute`].
#[derive(Copy, Clone)]
pub struct MemorySpaceMappingAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> MemorySpaceMappingAttributeRef<'c, 't> {
    /// Returns the memory space stored in this mapping attribute.
    pub fn address_space(&self) -> Result<AddressSpace, Error> {
        let value = unsafe { StringRef::from_c_api(mlirGpuMemorySpaceMappingAttrGetAddressSpace(self.handle)) };
        let value = value.as_str().map_err(|_| Error::invalid_argument("invalid `#gpu.memory_space` attribute"))?;
        AddressSpace::from_str(value).ok_or_else(|| Error::invalid_argument("invalid `#gpu.memory_space` attribute"))
    }
}

impl<'c, 't> Attribute<'c, 't> for MemorySpaceMappingAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if handle.ptr.is_null() {
            return Err(Error::internal("expected non-null MLIR attribute handle"));
        }
        if unsafe { mlirAttributeIsAGpuMemorySpaceMappingAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected MLIR attribute handle"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(MemorySpaceMappingAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

/// Processor identifier for GPU parallel-loop mapping attributes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Processor {
    /// Block X processor dimension.
    BlockX,

    /// Block Y processor dimension.
    BlockY,

    /// Block Z processor dimension.
    BlockZ,

    /// Thread X processor dimension.
    ThreadX,

    /// Thread Y processor dimension.
    ThreadY,

    /// Thread Z processor dimension.
    ThreadZ,

    /// Sequential processor mapping.
    Sequential,
}

impl Processor {
    /// Returns the MLIR spelling of this processor identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::BlockX => "block_x",
            Self::BlockY => "block_y",
            Self::BlockZ => "block_z",
            Self::ThreadX => "thread_x",
            Self::ThreadY => "thread_y",
            Self::ThreadZ => "thread_z",
            Self::Sequential => "sequential",
        }
    }

    /// Parses the MLIR spelling of this processor identifier.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "block_x" => Some(Self::BlockX),
            "block_y" => Some(Self::BlockY),
            "block_z" => Some(Self::BlockZ),
            "thread_x" => Some(Self::ThreadX),
            "thread_y" => Some(Self::ThreadY),
            "thread_z" => Some(Self::ThreadZ),
            "sequential" => Some(Self::Sequential),
            _ => None,
        }
    }
}

/// GPU parallel-loop dimension mapping [`Attribute`].
#[derive(Copy, Clone)]
pub struct ParallelLoopDimMappingAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> ParallelLoopDimMappingAttributeRef<'c, 't> {
    /// Returns the processor mapped to this loop dimension.
    pub fn processor(&self) -> Result<Processor, Error> {
        let processor = unsafe { StringRef::from_c_api(mlirGpuParallelLoopDimMappingAttrGetProcessor(self.handle)) };
        processor
            .as_str()
            .ok()
            .and_then(Processor::from_str)
            .ok_or_else(|| Error::invalid_argument("invalid `processor` field in `#gpu.loop_dim_map` attribute"))
    }

    /// Returns the affine map used to preprocess processor identifiers.
    pub fn map(&self) -> Result<AffineMap<'c, 't>, Error> {
        unsafe {
            AffineMap::from_c_api(mlirGpuParallelLoopDimMappingAttrGetMap(self.handle), self.context)
                .map_err(|_| Error::invalid_argument("invalid `map` field in `#gpu.loop_dim_map` attribute"))
        }
    }

    /// Returns the affine map used to compute the processor identifier bound.
    pub fn bound(&self) -> Result<AffineMap<'c, 't>, Error> {
        unsafe {
            AffineMap::from_c_api(mlirGpuParallelLoopDimMappingAttrGetBound(self.handle), self.context)
                .map_err(|_| Error::invalid_argument("invalid `bound` field in `#gpu.loop_dim_map` attribute"))
        }
    }
}

impl<'c, 't> Attribute<'c, 't> for ParallelLoopDimMappingAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if handle.ptr.is_null() {
            return Err(Error::internal("expected non-null MLIR attribute handle"));
        }
        if unsafe { mlirAttributeIsAGpuParallelLoopDimMappingAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected MLIR attribute handle"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(ParallelLoopDimMappingAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

impl<'t> Context<'t> {
    /// Creates a GPU [`MappingMaskAttributeRef`] owned by this [`Context`].
    pub fn gpu_mapping_mask_attribute<'c>(&'c self, mask: u64) -> Result<MappingMaskAttributeRef<'c, 't>, Error> {
        self.load_dialect(DialectHandle::gpu()?)?;
        unsafe {
            MappingMaskAttributeRef::from_c_api(mlirGpuMappingMaskAttrGet(*self.handle.borrow_mut(), mask), self)
                .map_err(|_| Error::invalid_argument("invalid arguments to `Context::gpu_mapping_mask_attribute`"))
        }
    }

    /// Creates a GPU [`MemorySpaceMappingAttributeRef`] owned by this [`Context`].
    pub fn gpu_memory_space_mapping_attribute<'c>(
        &'c self,
        address_space: AddressSpace,
    ) -> Result<MemorySpaceMappingAttributeRef<'c, 't>, Error> {
        self.load_dialect(DialectHandle::gpu()?)?;
        let address_space = StringRef::from(address_space.as_str());
        unsafe {
            MemorySpaceMappingAttributeRef::from_c_api(
                mlirGpuMemorySpaceMappingAttrGet(*self.handle.borrow_mut(), address_space.to_c_api()),
                self,
            )
            .map_err(|_| Error::invalid_argument("invalid arguments to `Context::gpu_memory_space_mapping_attribute`"))
        }
    }

    /// Creates a GPU [`ParallelLoopDimMappingAttributeRef`] owned by this [`Context`].
    ///
    /// # Parameters
    ///
    ///   - `processor`: Processor identifier to map this loop dimension to.
    ///   - `map`: Affine map used to preprocess processor identifiers.
    ///   - `bound`: Affine map used to compute the processor identifier bound.
    pub fn gpu_parallel_loop_dim_mapping_attribute<'c>(
        &'c self,
        processor: Processor,
        map: AffineMap<'c, 't>,
        bound: AffineMap<'c, 't>,
    ) -> Result<ParallelLoopDimMappingAttributeRef<'c, 't>, Error> {
        self.load_dialect(DialectHandle::gpu()?)?;
        let processor = StringRef::from(processor.as_str());
        unsafe {
            ParallelLoopDimMappingAttributeRef::from_c_api(
                mlirGpuParallelLoopDimMappingAttrGet(
                    *self.handle.borrow_mut(),
                    processor.to_c_api(),
                    map.to_c_api(),
                    bound.to_c_api(),
                ),
                self,
            )
            .map_err(|_| {
                Error::invalid_argument("invalid arguments to `Context::gpu_parallel_loop_dim_mapping_attribute`")
            })
        }
    }

    /// Creates the typed array form used by MLIR for GPU parallel-loop mapping attributes.
    pub fn gpu_parallel_loop_mapping_attribute<'c>(
        &'c self,
        mappings: &[ParallelLoopDimMappingAttributeRef<'c, 't>],
    ) -> ArrayAttributeRef<'c, 't> {
        self.array_attribute(mappings)
    }
}

impl<'t> Context<'t> {
    /// Creates a GPU [`KernelMetadataAttributeRef`] owned by this [`Context`].
    ///
    /// # Parameters
    ///
    ///   - `name`: Kernel symbol name.
    ///   - `function_type`: Function type used by the compiled kernel.
    ///   - `argument_attributes`: Optional argument attribute array following MLIR function interface constraints.
    ///   - `metadata`: Optional dictionary with target-specific kernel metadata.
    pub fn gpu_kernel_metadata_attribute<'c>(
        &'c self,
        name: &str,
        function_type: FunctionTypeRef<'c, 't>,
        argument_attributes: Option<ArrayAttributeRef<'c, 't>>,
        metadata: Option<DictionaryAttributeRef<'c, 't>>,
    ) -> Result<KernelMetadataAttributeRef<'c, 't>, Error> {
        self.load_dialect(DialectHandle::gpu()?)?;
        let name = StringRef::from(name);
        Ok(unsafe {
            let argument_attributes = argument_attributes
                .map(|attribute| attribute.to_c_api())
                .unwrap_or_else(|| self.null_attribute().to_c_api());
            let metadata =
                metadata.map(|attribute| attribute.to_c_api()).unwrap_or_else(|| self.null_attribute().to_c_api());
            KernelMetadataAttributeRef {
                handle: mlirGpuKernelMetadataAttrGet(
                    name.to_c_api(),
                    function_type.to_c_api(),
                    argument_attributes,
                    metadata,
                ),
                context: self,
            }
        })
    }

    /// Creates a GPU [`KernelTableAttributeRef`] owned by this [`Context`].
    ///
    /// # Parameters
    ///
    ///   - `kernels`: Kernel metadata entries to include in the table.
    pub fn gpu_kernel_table_attribute<'c>(
        &'c self,
        kernels: &[KernelMetadataAttributeRef<'c, 't>],
    ) -> Result<KernelTableAttributeRef<'c, 't>, Error> {
        self.load_dialect(DialectHandle::gpu()?)?;
        Ok(unsafe {
            let kernels = kernels.iter().map(|kernel| kernel.to_c_api()).collect::<Vec<_>>();
            KernelTableAttributeRef {
                handle: mlirGpuKernelTableAttrGet(
                    *self.handle.borrow_mut(),
                    kernels.len().cast_signed(),
                    kernels.as_ptr(),
                ),
                context: self,
            }
        })
    }

    /// Creates a GPU [`SelectObjectAttributeRef`] owned by this [`Context`].
    ///
    /// # Parameters
    ///
    ///   - `target`: Optional target selector. When omitted, MLIR selects the first object in a `gpu.binary`.
    pub fn gpu_select_object_attribute<'c>(
        &'c self,
        target: Option<AttributeRef<'c, 't>>,
    ) -> Result<SelectObjectAttributeRef<'c, 't>, Error> {
        self.load_dialect(DialectHandle::gpu()?)?;
        unsafe {
            let target = target.unwrap_or_else(|| self.null_attribute());
            let handle = mlirGpuSelectObjectAttrGet(*self.handle.borrow_mut(), target.to_c_api());
            if handle.ptr.is_null() {
                return Err(Error::invalid_argument("invalid GPU object selector"));
            }
            Ok(SelectObjectAttributeRef { handle, context: self })
        }
    }

    /// Selects the GPU object identified by `target` for embedding, with the given priority for its global constructor
    /// and destructor. A non-negative integer target selects an object by index, and a GPU target attribute selects the
    /// object built for that target.
    pub fn gpu_select_object_attribute_with_priority<'c>(
        &'c self,
        target: AttributeRef<'c, 't>,
        priority: u16,
    ) -> Result<SelectObjectAttributeRef<'c, 't>, Error> {
        self.load_dialect(DialectHandle::gpu()?)?;
        unsafe {
            let handle = mlirGpuSelectObjectAttrGetWithPriority(*self.handle.borrow_mut(), target.to_c_api(), priority);
            if handle.ptr.is_null() {
                return Err(Error::invalid_argument("invalid GPU object selector"));
            }
            Ok(SelectObjectAttributeRef { handle, context: self })
        }
    }

    /// Creates a GPU [`ObjectAttributeRef`] owned by this [`Context`].
    ///
    /// # Parameters
    ///
    ///   - `target`: Attribute describing the target this object was built for.
    ///   - `format`: Object payload format.
    ///   - `object`: Serialized object payload.
    ///   - `properties`: Optional object properties dictionary.
    ///   - `kernels`: Optional kernel metadata table.
    pub fn gpu_object_attribute<'c, T: Attribute<'c, 't>, S: AsRef<str>>(
        &'c self,
        target: T,
        format: ObjectFormat,
        object: S,
        properties: Option<AttributeRef<'c, 't>>,
        kernels: Option<AttributeRef<'c, 't>>,
    ) -> Result<ObjectAttributeRef<'c, 't>, Error> {
        self.load_dialect(DialectHandle::gpu()?)?;
        Ok(unsafe {
            let properties = properties.unwrap_or_else(|| self.null_attribute());
            let kernels = kernels.unwrap_or_else(|| self.null_attribute());
            let object = StringRef::from(object.as_ref());
            let handle = if kernels.to_c_api().ptr.is_null() {
                mlirGPUObjectAttrGet(
                    *self.handle.borrow(),
                    target.to_c_api(),
                    format as u32,
                    object.to_c_api(),
                    properties.to_c_api(),
                )
            } else {
                mlirGPUObjectAttrGetWithKernels(
                    *self.handle.borrow(),
                    target.to_c_api(),
                    format as u32,
                    object.to_c_api(),
                    properties.to_c_api(),
                    kernels.to_c_api(),
                )
            };
            ObjectAttributeRef { handle, context: self }
        })
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::attributes::tests::{test_attribute_casting, test_attribute_display_and_debug};

    use super::*;

    #[test]
    fn test_object_format() {
        assert_eq!(ObjectFormat::Offload.as_str(), "offload");
        assert_eq!(ObjectFormat::Assembly.as_str(), "assembly");
        assert_eq!(ObjectFormat::Binary.as_str(), "bin");
        assert_eq!(ObjectFormat::FatBinary.as_str(), "fatbin");
        assert_eq!(ObjectFormat::from_c_api(1).unwrap(), ObjectFormat::Offload);
        assert_eq!(ObjectFormat::from_c_api(2).unwrap(), ObjectFormat::Assembly);
        assert_eq!(ObjectFormat::from_c_api(3).unwrap(), ObjectFormat::Binary);
        assert_eq!(ObjectFormat::from_c_api(4).unwrap(), ObjectFormat::FatBinary);
        assert!(ObjectFormat::from_c_api(0).is_err());
    }

    #[test]
    fn test_object_attribute() {
        let context = Context::new();
        let target = context.unit_attribute();
        let properties = context.dictionary_attribute(&[]);
        let attribute = context
            .gpu_object_attribute(target, ObjectFormat::FatBinary, "payload", Some(properties.as_ref()), None)
            .unwrap();

        assert_eq!(attribute.target().unwrap(), target);
        assert_eq!(attribute.format().unwrap(), ObjectFormat::FatBinary);
        assert_eq!(attribute.object().as_str(), Ok("payload"));
        assert_eq!(attribute.properties().unwrap(), Some(properties.as_ref()));
        assert_eq!(attribute.kernels().unwrap(), None);
    }

    #[test]
    fn test_object_attribute_equality() {
        let context = Context::new();
        let target = context.unit_attribute();

        // Same attributes from the same context must be equal because they are "uniqued".
        let attribute_1 = context.gpu_object_attribute(target, ObjectFormat::FatBinary, "payload", None, None).unwrap();
        let attribute_2 = context.gpu_object_attribute(target, ObjectFormat::FatBinary, "payload", None, None).unwrap();
        assert_eq!(attribute_1, attribute_2);

        // Different attributes from the same context must not be equal.
        let attribute_2 = context.gpu_object_attribute(target, ObjectFormat::Binary, "payload", None, None).unwrap();
        assert_ne!(attribute_1, attribute_2);

        // Same attributes from different contexts must not be equal.
        let context = Context::new();
        let target = context.unit_attribute();
        let attribute_2 = context.gpu_object_attribute(target, ObjectFormat::FatBinary, "payload", None, None).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_object_attribute_display_and_debug() {
        let context = Context::new();
        let target = context.unit_attribute();
        let attribute = context.gpu_object_attribute(target, ObjectFormat::FatBinary, "payload", None, None).unwrap();
        test_attribute_display_and_debug(attribute, "#gpu.object<unit, \"payload\">");
    }

    #[test]
    fn test_object_attribute_casting() {
        let context = Context::new();
        let target = context.unit_attribute();
        let attribute = context.gpu_object_attribute(target, ObjectFormat::FatBinary, "payload", None, None).unwrap();
        test_attribute_casting(attribute);
    }

    #[test]
    fn test_compilation_attributes() {
        let context = Context::new();
        let function_type = context.function_type::<crate::TypeRef, crate::TypeRef>(&[], &[]);
        let metadata = context.dictionary_attribute(&[]);

        let kernel_metadata =
            context.gpu_kernel_metadata_attribute("kernel", function_type, None, Some(metadata)).unwrap();
        test_attribute_display_and_debug(kernel_metadata, r#"#gpu.kernel_metadata<"kernel", () -> (), metadata = {}>"#);
        test_attribute_casting(kernel_metadata);

        let kernel_table = context.gpu_kernel_table_attribute(&[kernel_metadata]).unwrap();
        test_attribute_display_and_debug(
            kernel_table,
            r#"#gpu.kernel_table<[#gpu.kernel_metadata<"kernel", () -> (), metadata = {}>]>"#,
        );
        test_attribute_casting(kernel_table);

        let empty_kernel_table = context.gpu_kernel_table_attribute(&[]).unwrap();
        test_attribute_display_and_debug(empty_kernel_table, "#gpu.kernel_table<>");

        let select_object = context.gpu_select_object_attribute(None).unwrap();
        assert_eq!(select_object.target(), Ok(None));
        assert_eq!(select_object.priority(), 123);
        test_attribute_display_and_debug(select_object, "#gpu.select_object");
        test_attribute_casting(select_object);
    }

    #[test]
    fn test_select_object_priority() {
        let context = Context::new();
        let target = context.integer_attribute(context.i64_type(), 0);
        let attribute = context.gpu_select_object_attribute_with_priority(target.as_ref(), 101).unwrap();
        assert_eq!(attribute.target(), Ok(Some(target.as_ref())));
        assert_eq!(attribute.priority(), 101);
        assert_eq!(attribute.as_ref(), context.parse_attribute("#gpu.select_object<0, priority = 101>").unwrap());
        assert!(context.gpu_select_object_attribute_with_priority(context.unit_attribute().as_ref(), 101).is_err());
        let wide = context.integer_attribute_from_words(context.i128_type(), &[0, 1]);
        assert!(context.gpu_select_object_attribute_with_priority(wide.as_ref(), 101).is_err());
    }

    #[test]
    fn test_address_space_attribute() {
        let context = Context::new();
        let attribute = context.gpu_address_space_attribute(AddressSpace::Workgroup).unwrap();
        assert_eq!(&context, attribute.context());
        assert_eq!(attribute.value().unwrap(), AddressSpace::Workgroup);
    }

    #[test]
    fn test_address_space_attribute_equality() {
        let context = Context::new();

        // Same attributes from the same context must be equal because they are "uniqued".
        let attribute_1 = context.gpu_address_space_attribute(AddressSpace::Workgroup).unwrap();
        let attribute_2 = context.gpu_address_space_attribute(AddressSpace::Workgroup).unwrap();
        assert_eq!(attribute_1, attribute_2);

        // Different attributes from the same context must not be equal.
        let attribute_2 = context.gpu_address_space_attribute(AddressSpace::Private).unwrap();
        assert_ne!(attribute_1, attribute_2);

        // Same attributes from different contexts must not be equal.
        let context = Context::new();
        let attribute_2 = context.gpu_address_space_attribute(AddressSpace::Workgroup).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_address_space_attribute_display_and_debug() {
        let context = Context::new();
        let attribute = context.gpu_address_space_attribute(AddressSpace::Workgroup).unwrap();
        test_attribute_display_and_debug(attribute, "#gpu.address_space<workgroup>");
    }

    #[test]
    fn test_address_space_attribute_casting() {
        let context = Context::new();
        let attribute = context.gpu_address_space_attribute(AddressSpace::Workgroup).unwrap();
        test_attribute_casting(attribute);
    }

    #[test]
    fn test_dimension_attribute() {
        let context = Context::new();
        let attribute = context.gpu_dimension_attribute(Dimension::X).unwrap();
        assert_eq!(&context, attribute.context());
        assert_eq!(attribute.value().unwrap(), Dimension::X);
    }

    #[test]
    fn test_dimension_attribute_equality() {
        let context = Context::new();

        // Same attributes from the same context must be equal because they are "uniqued".
        let attribute_1 = context.gpu_dimension_attribute(Dimension::X).unwrap();
        let attribute_2 = context.gpu_dimension_attribute(Dimension::X).unwrap();
        assert_eq!(attribute_1, attribute_2);

        // Different attributes from the same context must not be equal.
        let attribute_2 = context.gpu_dimension_attribute(Dimension::Y).unwrap();
        assert_ne!(attribute_1, attribute_2);

        // Same attributes from different contexts must not be equal.
        let context = Context::new();
        let attribute_2 = context.gpu_dimension_attribute(Dimension::X).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_dimension_attribute_display_and_debug() {
        let context = Context::new();
        let attribute = context.gpu_dimension_attribute(Dimension::X).unwrap();
        test_attribute_display_and_debug(attribute, "#gpu.dim<x>");
    }

    #[test]
    fn test_dimension_attribute_casting() {
        let context = Context::new();
        let attribute = context.gpu_dimension_attribute(Dimension::X).unwrap();
        test_attribute_casting(attribute);
    }

    #[test]
    fn test_all_reduce_operation_kind_attribute() {
        let context = Context::new();
        let attribute = context.gpu_all_reduce_operation_kind_attribute(AllReduceOperationKind::Add).unwrap();
        assert_eq!(&context, attribute.context());
        assert_eq!(attribute.value().unwrap(), AllReduceOperationKind::Add);
    }

    #[test]
    fn test_all_reduce_operation_kind_attribute_equality() {
        let context = Context::new();

        // Same attributes from the same context must be equal because they are "uniqued".
        let attribute_1 = context.gpu_all_reduce_operation_kind_attribute(AllReduceOperationKind::Add).unwrap();
        let attribute_2 = context.gpu_all_reduce_operation_kind_attribute(AllReduceOperationKind::Add).unwrap();
        assert_eq!(attribute_1, attribute_2);

        // Different attributes from the same context must not be equal.
        let attribute_2 = context.gpu_all_reduce_operation_kind_attribute(AllReduceOperationKind::Xor).unwrap();
        assert_ne!(attribute_1, attribute_2);

        // Same attributes from different contexts must not be equal.
        let context = Context::new();
        let attribute_2 = context.gpu_all_reduce_operation_kind_attribute(AllReduceOperationKind::Add).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_all_reduce_operation_kind_attribute_display_and_debug() {
        let context = Context::new();
        let attribute = context.gpu_all_reduce_operation_kind_attribute(AllReduceOperationKind::Add).unwrap();
        test_attribute_display_and_debug(attribute, "#gpu.all_reduce_op<add>");
    }

    #[test]
    fn test_all_reduce_operation_kind_attribute_casting() {
        let context = Context::new();
        let attribute = context.gpu_all_reduce_operation_kind_attribute(AllReduceOperationKind::Add).unwrap();
        test_attribute_casting(attribute);
    }

    #[test]
    fn test_shuffle_mode_attribute() {
        let context = Context::new();
        let attribute = context.gpu_shuffle_mode_attribute(ShuffleMode::Xor).unwrap();
        assert_eq!(&context, attribute.context());
        assert_eq!(attribute.value().unwrap(), ShuffleMode::Xor);
    }

    #[test]
    fn test_shuffle_mode_attribute_equality() {
        let context = Context::new();

        // Same attributes from the same context must be equal because they are "uniqued".
        let attribute_1 = context.gpu_shuffle_mode_attribute(ShuffleMode::Xor).unwrap();
        let attribute_2 = context.gpu_shuffle_mode_attribute(ShuffleMode::Xor).unwrap();
        assert_eq!(attribute_1, attribute_2);

        // Different attributes from the same context must not be equal.
        let attribute_2 = context.gpu_shuffle_mode_attribute(ShuffleMode::Down).unwrap();
        assert_ne!(attribute_1, attribute_2);

        // Same attributes from different contexts must not be equal.
        let context = Context::new();
        let attribute_2 = context.gpu_shuffle_mode_attribute(ShuffleMode::Xor).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_shuffle_mode_attribute_display_and_debug() {
        let context = Context::new();
        let attribute = context.gpu_shuffle_mode_attribute(ShuffleMode::Xor).unwrap();
        test_attribute_display_and_debug(attribute, "#gpu.shuffle_mode<xor>");
    }

    #[test]
    fn test_shuffle_mode_attribute_casting() {
        let context = Context::new();
        let attribute = context.gpu_shuffle_mode_attribute(ShuffleMode::Xor).unwrap();
        test_attribute_casting(attribute);
    }

    #[test]
    fn test_mma_elementwise_operation_attribute() {
        let context = Context::new();
        let attribute = context.gpu_mma_elementwise_operation_attribute(MmaElementwiseOperation::AddFloat).unwrap();
        assert_eq!(&context, attribute.context());
        assert_eq!(attribute.value().unwrap(), MmaElementwiseOperation::AddFloat);
    }

    #[test]
    fn test_mma_elementwise_operation_attribute_equality() {
        let context = Context::new();

        // Same attributes from the same context must be equal because they are "uniqued".
        let attribute_1 = context.gpu_mma_elementwise_operation_attribute(MmaElementwiseOperation::AddFloat).unwrap();
        let attribute_2 = context.gpu_mma_elementwise_operation_attribute(MmaElementwiseOperation::AddFloat).unwrap();
        assert_eq!(attribute_1, attribute_2);

        // Different attributes from the same context must not be equal.
        let attribute_2 =
            context.gpu_mma_elementwise_operation_attribute(MmaElementwiseOperation::MultiplyFloat).unwrap();
        assert_ne!(attribute_1, attribute_2);

        // Same attributes from different contexts must not be equal.
        let context = Context::new();
        let attribute_2 = context.gpu_mma_elementwise_operation_attribute(MmaElementwiseOperation::AddFloat).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_mma_elementwise_operation_attribute_display_and_debug() {
        let context = Context::new();
        let attribute = context.gpu_mma_elementwise_operation_attribute(MmaElementwiseOperation::AddFloat).unwrap();
        test_attribute_display_and_debug(attribute, "#gpu.mma_element_wise<addf>");
    }

    #[test]
    fn test_mma_elementwise_operation_attribute_casting() {
        let context = Context::new();
        let attribute = context.gpu_mma_elementwise_operation_attribute(MmaElementwiseOperation::AddFloat).unwrap();
        test_attribute_casting(attribute);
    }

    #[test]
    fn test_prune_2_to_4_sparse_matrix_flag_attribute() {
        let context = Context::new();
        let attribute =
            context.gpu_prune_2_to_4_sparse_matrix_flag_attribute(Prune2To4SparseMatrixFlag::PruneOnly).unwrap();
        assert_eq!(&context, attribute.context());
        assert_eq!(attribute.value().unwrap(), Prune2To4SparseMatrixFlag::PruneOnly);
    }

    #[test]
    fn test_prune_2_to_4_sparse_matrix_flag_attribute_equality() {
        let context = Context::new();

        // Same attributes from the same context must be equal because they are "uniqued".
        let attribute_1 =
            context.gpu_prune_2_to_4_sparse_matrix_flag_attribute(Prune2To4SparseMatrixFlag::PruneOnly).unwrap();
        let attribute_2 =
            context.gpu_prune_2_to_4_sparse_matrix_flag_attribute(Prune2To4SparseMatrixFlag::PruneOnly).unwrap();
        assert_eq!(attribute_1, attribute_2);

        // Different attributes from the same context must not be equal.
        let attribute_2 = context
            .gpu_prune_2_to_4_sparse_matrix_flag_attribute(Prune2To4SparseMatrixFlag::PruneAndCheck)
            .unwrap();
        assert_ne!(attribute_1, attribute_2);

        // Same attributes from different contexts must not be equal.
        let context = Context::new();
        let attribute_2 =
            context.gpu_prune_2_to_4_sparse_matrix_flag_attribute(Prune2To4SparseMatrixFlag::PruneOnly).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_prune_2_to_4_sparse_matrix_flag_attribute_display_and_debug() {
        let context = Context::new();
        let attribute =
            context.gpu_prune_2_to_4_sparse_matrix_flag_attribute(Prune2To4SparseMatrixFlag::PruneOnly).unwrap();
        test_attribute_display_and_debug(attribute, "#gpu.prune_2to4_spmat_flag<PRUNE_ONLY>");
    }

    #[test]
    fn test_prune_2_to_4_sparse_matrix_flag_attribute_casting() {
        let context = Context::new();
        let attribute =
            context.gpu_prune_2_to_4_sparse_matrix_flag_attribute(Prune2To4SparseMatrixFlag::PruneOnly).unwrap();
        test_attribute_casting(attribute);
    }

    #[test]
    fn test_matrix_transpose_mode_attribute() {
        let context = Context::new();
        let attribute = context.gpu_matrix_transpose_mode_attribute(MatrixTransposeMode::NonTranspose).unwrap();
        assert_eq!(&context, attribute.context());
        assert_eq!(attribute.value().unwrap(), MatrixTransposeMode::NonTranspose);
    }

    #[test]
    fn test_matrix_transpose_mode_attribute_equality() {
        let context = Context::new();

        // Same attributes from the same context must be equal because they are "uniqued".
        let attribute_1 = context.gpu_matrix_transpose_mode_attribute(MatrixTransposeMode::NonTranspose).unwrap();
        let attribute_2 = context.gpu_matrix_transpose_mode_attribute(MatrixTransposeMode::NonTranspose).unwrap();
        assert_eq!(attribute_1, attribute_2);

        // Different attributes from the same context must not be equal.
        let attribute_2 = context.gpu_matrix_transpose_mode_attribute(MatrixTransposeMode::Transpose).unwrap();
        assert_ne!(attribute_1, attribute_2);

        // Same attributes from different contexts must not be equal.
        let context = Context::new();
        let attribute_2 = context.gpu_matrix_transpose_mode_attribute(MatrixTransposeMode::NonTranspose).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_matrix_transpose_mode_attribute_display_and_debug() {
        let context = Context::new();
        let attribute = context.gpu_matrix_transpose_mode_attribute(MatrixTransposeMode::NonTranspose).unwrap();
        test_attribute_display_and_debug(attribute, "#gpu.mat_transpose_mode<NON_TRANSPOSE>");
    }

    #[test]
    fn test_matrix_transpose_mode_attribute_casting() {
        let context = Context::new();
        let attribute = context.gpu_matrix_transpose_mode_attribute(MatrixTransposeMode::NonTranspose).unwrap();
        test_attribute_casting(attribute);
    }

    #[test]
    fn test_sp_gemm_work_kind_attribute() {
        let context = Context::new();
        let attribute = context.gpu_sp_gemm_work_kind_attribute(SpGemmWorkKind::WorkEstimation).unwrap();
        assert_eq!(&context, attribute.context());
        assert_eq!(attribute.value().unwrap(), SpGemmWorkKind::WorkEstimation);
    }

    #[test]
    fn test_sp_gemm_work_kind_attribute_equality() {
        let context = Context::new();

        // Same attributes from the same context must be equal because they are "uniqued".
        let attribute_1 = context.gpu_sp_gemm_work_kind_attribute(SpGemmWorkKind::WorkEstimation).unwrap();
        let attribute_2 = context.gpu_sp_gemm_work_kind_attribute(SpGemmWorkKind::WorkEstimation).unwrap();
        assert_eq!(attribute_1, attribute_2);

        // Different attributes from the same context must not be equal.
        let attribute_2 = context.gpu_sp_gemm_work_kind_attribute(SpGemmWorkKind::Compute).unwrap();
        assert_ne!(attribute_1, attribute_2);

        // Same attributes from different contexts must not be equal.
        let context = Context::new();
        let attribute_2 = context.gpu_sp_gemm_work_kind_attribute(SpGemmWorkKind::WorkEstimation).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_sp_gemm_work_kind_attribute_display_and_debug() {
        let context = Context::new();
        let attribute = context.gpu_sp_gemm_work_kind_attribute(SpGemmWorkKind::WorkEstimation).unwrap();
        test_attribute_display_and_debug(attribute, "#gpu.spgemm_work_estimation_or_compute_kind<WORK_ESTIMATION>");
    }

    #[test]
    fn test_sp_gemm_work_kind_attribute_casting() {
        let context = Context::new();
        let attribute = context.gpu_sp_gemm_work_kind_attribute(SpGemmWorkKind::WorkEstimation).unwrap();
        test_attribute_casting(attribute);
    }

    #[test]
    fn test_broadcast_type_attribute() {
        let context = Context::new();
        let attribute = context.gpu_broadcast_type_attribute(BroadcastType::FirstActiveLane).unwrap();
        assert_eq!(&context, attribute.context());
        assert_eq!(attribute.value().unwrap(), BroadcastType::FirstActiveLane);
    }

    #[test]
    fn test_broadcast_type_attribute_equality() {
        let context = Context::new();

        // Same attributes from the same context must be equal because they are "uniqued".
        let attribute_1 = context.gpu_broadcast_type_attribute(BroadcastType::FirstActiveLane).unwrap();
        let attribute_2 = context.gpu_broadcast_type_attribute(BroadcastType::FirstActiveLane).unwrap();
        assert_eq!(attribute_1, attribute_2);

        // Different attributes from the same context must not be equal.
        let attribute_2 = context.gpu_broadcast_type_attribute(BroadcastType::SpecificLane).unwrap();
        assert_ne!(attribute_1, attribute_2);

        // Same attributes from different contexts must not be equal.
        let context = Context::new();
        let attribute_2 = context.gpu_broadcast_type_attribute(BroadcastType::FirstActiveLane).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_broadcast_type_attribute_display_and_debug() {
        let context = Context::new();
        let attribute = context.gpu_broadcast_type_attribute(BroadcastType::FirstActiveLane).unwrap();
        test_attribute_display_and_debug(attribute, "#gpu.broadcast<first_active_lane>");
    }

    #[test]
    fn test_broadcast_type_attribute_casting() {
        let context = Context::new();
        let attribute = context.gpu_broadcast_type_attribute(BroadcastType::FirstActiveLane).unwrap();
        test_attribute_casting(attribute);
    }

    #[test]
    fn test_mapping_id() {
        assert_eq!(MappingId::DimensionX.as_str(), "x");
        assert_eq!(MappingId::DimensionY.as_str(), "y");
        assert_eq!(MappingId::DimensionZ.as_str(), "z");
        assert_eq!(MappingId::LinearDimension0.as_str(), "linear_dim_0");
        assert_eq!(MappingId::LinearDimension9.as_str(), "linear_dim_9");
        assert_eq!(MappingId::from_str("x"), Some(MappingId::DimensionX));
        assert_eq!(MappingId::from_str("linear_dim_0"), Some(MappingId::LinearDimension0));
        assert_eq!(MappingId::from_str("linear_dim_9"), Some(MappingId::LinearDimension9));
        assert_eq!(MappingId::from_str("invalid"), None);
    }

    #[test]
    fn test_processor() {
        assert_eq!(Processor::BlockX.as_str(), "block_x");
        assert_eq!(Processor::BlockY.as_str(), "block_y");
        assert_eq!(Processor::BlockZ.as_str(), "block_z");
        assert_eq!(Processor::ThreadX.as_str(), "thread_x");
        assert_eq!(Processor::ThreadY.as_str(), "thread_y");
        assert_eq!(Processor::ThreadZ.as_str(), "thread_z");
        assert_eq!(Processor::Sequential.as_str(), "sequential");
        assert_eq!(Processor::from_str("block_x"), Some(Processor::BlockX));
        assert_eq!(Processor::from_str("thread_z"), Some(Processor::ThreadZ));
        assert_eq!(Processor::from_str("sequential"), Some(Processor::Sequential));
        assert_eq!(Processor::from_str("invalid"), None);
    }

    #[test]
    fn test_device_mapping_attributes() {
        let context = Context::new();
        let block = context.gpu_block_mapping_attribute(MappingId::DimensionX).unwrap();
        let warpgroup = context.gpu_warpgroup_mapping_attribute(MappingId::DimensionY).unwrap();
        let warp = context.gpu_warp_mapping_attribute(MappingId::DimensionZ).unwrap();
        let thread = context.gpu_thread_mapping_attribute(MappingId::LinearDimension0).unwrap();
        let lane = context.gpu_lane_mapping_attribute(MappingId::LinearDimension1).unwrap();
        let mask = context.gpu_mapping_mask_attribute(3).unwrap();
        let memory_space = context.gpu_memory_space_mapping_attribute(AddressSpace::Workgroup).unwrap();

        assert_eq!(&context, block.context());
        assert_eq!(block.value().unwrap(), MappingId::DimensionX);
        assert_eq!(warpgroup.value().unwrap(), MappingId::DimensionY);
        assert_eq!(warp.value().unwrap(), MappingId::DimensionZ);
        assert_eq!(thread.value().unwrap(), MappingId::LinearDimension0);
        assert_eq!(lane.value().unwrap(), MappingId::LinearDimension1);
        assert_eq!(mask.mask(), 3);
        assert_eq!(memory_space.address_space().unwrap(), AddressSpace::Workgroup);
    }

    #[test]
    fn test_device_mapping_attributes_equality() {
        let context = Context::new();

        let attribute_1 = context.gpu_block_mapping_attribute(MappingId::DimensionX).unwrap();
        let attribute_2 = context.gpu_block_mapping_attribute(MappingId::DimensionX).unwrap();
        assert_eq!(attribute_1, attribute_2);
        let attribute_2 = context.gpu_block_mapping_attribute(MappingId::DimensionY).unwrap();
        assert_ne!(attribute_1, attribute_2);
        let context_2 = Context::new();
        let attribute_2 = context_2.gpu_block_mapping_attribute(MappingId::DimensionX).unwrap();
        assert_ne!(attribute_1, attribute_2);

        assert_eq!(
            context.gpu_warpgroup_mapping_attribute(MappingId::DimensionX).unwrap(),
            context.gpu_warpgroup_mapping_attribute(MappingId::DimensionX).unwrap(),
        );
        assert_eq!(
            context.gpu_warp_mapping_attribute(MappingId::DimensionX).unwrap(),
            context.gpu_warp_mapping_attribute(MappingId::DimensionX).unwrap(),
        );
        assert_eq!(
            context.gpu_thread_mapping_attribute(MappingId::DimensionX).unwrap(),
            context.gpu_thread_mapping_attribute(MappingId::DimensionX).unwrap(),
        );
        assert_eq!(
            context.gpu_lane_mapping_attribute(MappingId::LinearDimension0).unwrap(),
            context.gpu_lane_mapping_attribute(MappingId::LinearDimension0).unwrap(),
        );
        assert_eq!(context.gpu_mapping_mask_attribute(3).unwrap(), context.gpu_mapping_mask_attribute(3).unwrap());
        assert_eq!(
            context.gpu_memory_space_mapping_attribute(AddressSpace::Workgroup).unwrap(),
            context.gpu_memory_space_mapping_attribute(AddressSpace::Workgroup).unwrap(),
        );
    }

    #[test]
    fn test_device_mapping_attributes_display_and_debug() {
        let context = Context::new();
        test_attribute_display_and_debug(
            context.gpu_block_mapping_attribute(MappingId::DimensionX).unwrap(),
            "#gpu.block<x>",
        );
        test_attribute_display_and_debug(
            context.gpu_warpgroup_mapping_attribute(MappingId::DimensionY).unwrap(),
            "#gpu.warpgroup<y>",
        );
        test_attribute_display_and_debug(
            context.gpu_warp_mapping_attribute(MappingId::DimensionZ).unwrap(),
            "#gpu.warp<z>",
        );
        test_attribute_display_and_debug(
            context.gpu_thread_mapping_attribute(MappingId::LinearDimension0).unwrap(),
            "#gpu.thread<linear_dim_0>",
        );
        test_attribute_display_and_debug(
            context.gpu_lane_mapping_attribute(MappingId::LinearDimension1).unwrap(),
            "#gpu.lane<linear_dim_1>",
        );
        test_attribute_display_and_debug(context.gpu_mapping_mask_attribute(3).unwrap(), "#gpu.mask<3>");
        test_attribute_display_and_debug(
            context.gpu_memory_space_mapping_attribute(AddressSpace::Workgroup).unwrap(),
            "#gpu.memory_space<workgroup>",
        );
    }

    #[test]
    fn test_device_mapping_attributes_casting() {
        let context = Context::new();
        test_attribute_casting(context.gpu_block_mapping_attribute(MappingId::DimensionX).unwrap());
        test_attribute_casting(context.gpu_warpgroup_mapping_attribute(MappingId::DimensionY).unwrap());
        test_attribute_casting(context.gpu_warp_mapping_attribute(MappingId::DimensionZ).unwrap());
        test_attribute_casting(context.gpu_thread_mapping_attribute(MappingId::LinearDimension0).unwrap());
        test_attribute_casting(context.gpu_lane_mapping_attribute(MappingId::LinearDimension1).unwrap());
        test_attribute_casting(context.gpu_mapping_mask_attribute(3).unwrap());
        test_attribute_casting(context.gpu_memory_space_mapping_attribute(AddressSpace::Workgroup).unwrap());
    }

    #[test]
    fn test_parallel_loop_dim_mapping_attribute() {
        let context = Context::new();
        let map = context.identity_affine_map(1);
        let bound = context.identity_affine_map(1);
        let attribute = context.gpu_parallel_loop_dim_mapping_attribute(Processor::BlockX, map, bound).unwrap();
        let mappings = context.gpu_parallel_loop_mapping_attribute(&[attribute]);

        assert_eq!(&context, attribute.context());
        assert_eq!(attribute.processor().unwrap(), Processor::BlockX);
        assert_eq!(attribute.map().unwrap(), map);
        assert_eq!(attribute.bound().unwrap(), bound);
        assert_eq!(mappings.len(), 1);
        assert_eq!(mappings.element(0).unwrap(), attribute.as_ref());
        assert!(mappings.element(1).is_err());
    }

    #[test]
    fn test_parallel_loop_dim_mapping_attribute_equality() {
        let context = Context::new();
        let map = context.identity_affine_map(1);
        let bound = context.identity_affine_map(1);

        let attribute_1 = context.gpu_parallel_loop_dim_mapping_attribute(Processor::BlockX, map, bound).unwrap();
        let attribute_2 = context.gpu_parallel_loop_dim_mapping_attribute(Processor::BlockX, map, bound).unwrap();
        assert_eq!(attribute_1, attribute_2);

        let attribute_2 = context.gpu_parallel_loop_dim_mapping_attribute(Processor::ThreadX, map, bound).unwrap();
        assert_ne!(attribute_1, attribute_2);

        let context = Context::new();
        let map = context.identity_affine_map(1);
        let bound = context.identity_affine_map(1);
        let attribute_2 = context.gpu_parallel_loop_dim_mapping_attribute(Processor::BlockX, map, bound).unwrap();
        assert_ne!(attribute_1, attribute_2);
    }

    #[test]
    fn test_parallel_loop_dim_mapping_attribute_display_and_debug() {
        let context = Context::new();
        let map = context.identity_affine_map(1);
        let bound = context.identity_affine_map(1);
        let attribute = context.gpu_parallel_loop_dim_mapping_attribute(Processor::BlockX, map, bound).unwrap();
        test_attribute_display_and_debug(
            attribute,
            "#gpu.loop_dim_map<processor = block_x, map = (d0) -> (d0), bound = (d0) -> (d0)>",
        );
    }

    #[test]
    fn test_parallel_loop_dim_mapping_attribute_casting() {
        let context = Context::new();
        let map = context.identity_affine_map(1);
        let bound = context.identity_affine_map(1);
        let attribute = context.gpu_parallel_loop_dim_mapping_attribute(Processor::BlockX, map, bound).unwrap();
        test_attribute_casting(attribute);
    }
}
