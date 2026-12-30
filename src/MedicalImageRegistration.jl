module MedicalImageRegistration

# GPU-first image registration for Julia
# One plain loop body per operation, run by AcceleratedKernels.jl; gradients by Enzyme.jl

# Dependencies
import AcceleratedKernels as AK
using Atomix
using Enzyme:
    Enzyme,
    EnzymeRules,
    Annotation,
    Active,
    Const,
    Duplicated,
    Reverse,
    ReverseWithPrimal

# How every loop runs, and how Enzyme goes back through it
include("loops.jl")

# Core operations
include("grid_sample.jl")
include("affine_grid.jl")
include("compose_affine.jl")
include("metrics.jl")
include("mi_loss.jl")

# Physical coordinates and anisotropic voxel support
include("physical.jl")

# Preprocessing pipeline for clinical CT registration
include("preprocess.jl")

# Transform resampling for multi-resolution workflows
include("resample_transform.jl")

# Registration types and algorithms
include("types.jl")
include("affine.jl")
include("syn.jl")

# Contrast CT to CT without contrast, by anatomy, in mm
include("anatomy.jl")

# Gradients: Enzyme rules, and the gradient of any loss
include("gradients.jl")

# High-level clinical registration workflow
include("clinical.jl")

# Exports - Core operations
export grid_sample
export affine_grid
export compose_affine
export mse_loss, dice_loss, dice_score, ncc_loss
export mi_loss, nmi_loss, loss_and_gradient

# Exports - Physical coordinates
export PhysicalImage
export affine_grid_physical
export resample

# Exports - Preprocessing
export center_of_mass, align_centers
export compute_overlap_region, crop_to_overlap
export window_intensity
export preprocess_for_registration, PreprocessInfo

# Exports - Transform resampling
export resample_displacement, resample_velocity
export upsample_affine_transform, upsample_affine_transform_physical
export invert_displacement

# Exports - SyN operations
export spatial_transform, diffeomorphic_transform, composition_transform
export gauss_smoothing, linear_elasticity

# Exports - Registration
export AffineRegistration, SyNRegistration
export register, transform, fit!, reset!, get_affine
export affine_transform, apply_flows

# Exports - Registration by anatomy
export AnatomyRegistration, register_anatomy
export transform_points, transform_image, transform_labels, volume_change

# Exports - Clinical workflow
export ClinicalRegistrationResult
export register_clinical, transform_clinical, transform_clinical_inverse

end # module
