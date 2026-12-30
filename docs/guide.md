# Guide

The [README](../README.md) shows how to register two CT scans of one body with `register_anatomy`. This page covers the other tools of the package. Every example runs as printed.

## Arrays

Images are Julia arrays with the spatial axes first.

| | This package | PyTorch and torchreg |
| :--- | :--- | :--- |
| 2D | (X, Y, C, N) | (N, C, Y, X) |
| 3D | (X, Y, Z, C, N) | (N, C, Z, Y, X) |

C is the number of channels and N is the number of images in a batch. `PhysicalImage` also takes a plain (X, Y, Z) volume.

## Processors and graphics cards

The type of the array decides where the work runs. Put both images on the same device, and give that array type to the registration.

| Device | Package | Array type | Tested |
| :--- | :--- | :--- | :--- |
| Any processor | none | `Array` | yes |
| NVIDIA | [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) | `CuArray` | yes |
| Apple | [Metal.jl](https://github.com/JuliaGPU/Metal.jl) | `MtlArray` | not in this version |
| AMD | [AMDGPU.jl](https://github.com/JuliaGPU/AMDGPU.jl) | `ROCArray` | not in this version |

Start Julia with several threads, such as `julia -t 8`, to use more of the processor.

## Shift, turn, scale, and shear

```julia
using MedicalImageRegistration

blob(x, y, z) = exp(-((x - 16)^2 + (y - 15)^2 / 2 + (z - 17)^2 / 3) / 40)
static = Float32[blob(x, y, z) for x in 1:32, y in 1:32, z in 1:32, c in 1:1, n in 1:1]
moving = Float32[
    blob(x - 2, y + 1, z)
    for x in 1:32, y in 1:32, z in 1:32, c in 1:1, n in 1:1
]

affine = AffineRegistration{Float32}(is_3d = true, scales = (2, 1), iterations = (100, 50))
moved = register(affine, moving, static)

matrix = get_affine(affine)             # in coordinates from -1 to 1
same_motion = transform(affine, moving) # any other image on the same voxels
```

On a graphics card, use `CuArray(moving)`, `CuArray(static)`, and `array_type = CuArray`.

## Smooth motion that can be inverted

```julia
syn = SyNRegistration{Float32}(scales = (2, 1), iterations = (30, 10), sigma_img = 0.03f0)
moved, static_moved, flow, inverse_flow = register(syn, moving, static)
```

Both images are blurred by `sigma_img * 200 / (smallest side)` voxels at each scale. The default of 0.2 suits images of about 200 voxels a side. Lower `sigma_img` for small images, as above.

## Losses

| Loss | Use |
| :--- | :--- |
| `mse_loss` | Both images show the same tissue with the same brightness |
| `ncc_loss` | The brightness differs slowly from place to place |
| `mi_loss`, `nmi_loss` | The brightness of the tissues differs, as between CT and MRI |
| `dice_loss` | Masks |

Any function that returns one number also works. Enzyme.jl finds the gradient.

```julia
smooth_absolute(moved, static) = sum(sqrt.((moved .- static).^2 .+ 0.01f0)) / length(moved)

moved = register(affine, moving, static; loss_fn = smooth_absolute)
value, gradient = loss_and_gradient(smooth_absolute, moving, static)
```

On a graphics card, write the loss with broadcasts and sums over the whole image, or with the losses above. A loop over single voxels stops with an error.

## CT numbers kept as they are

Interpolation averages neighboring voxels and so creates new CT numbers. With `final_interpolation = :nearest`, every CT number in the result is one from the original scan. The fit itself still uses linear interpolation.

```julia
moved = register(affine, moving, static; final_interpolation = :nearest)
issubset(Set(moved), Set(moving)) # true
```

Use `:nearest` where CT numbers are measured, as in calcium scoring at 130 HU, and the default for viewing.

## Scans with different voxel sizes

`register_clinical` aligns the centers of mass, crops both scans to the part they share, registers them at one voxel size, and applies the motion to the original scan.

```julia
thick = PhysicalImage(static[:, :, 1:3:end, :, :]; spacing = (1.0f0, 1.0f0, 3.0f0))
thin = PhysicalImage(moving; spacing = (1.0f0, 1.0f0, 1.0f0))

result = register_clinical(
    thin,
    thick;
    registration_resolution = 2.0f0,
    loss_fn = mi_loss,
    window_hu = false,
    com_threshold = 0.1,
    affine_scales = (2, 1),
    affine_iterations = (50, 25),
    verbose = false,
)

result.moved_image # `thin` on the voxels of `thick`
result.metrics     # mutual information before and after
mask = transform_clinical(result, thin; interpolation = :nearest)
```

For smooth motion, add `registration_type = :syn`. With `compute_inverse = true` as well, `transform_clinical_inverse` brings images back the other way.

For real CT scans, leave out `window_hu` and `com_threshold`: their defaults are in HU. For a scan with contrast and one without, `register_anatomy` is the better choice.

## Everything else

Each function has a help text, as in `?register_anatomy`.

- **Points, images, and labels after `register_anatomy`:** `transform_points`, `transform_image`, `transform_labels`, `volume_change`
- **Building blocks:** `grid_sample`, `affine_grid`, `affine_grid_physical`, `compose_affine`, `affine_transform`, `spatial_transform`, `diffeomorphic_transform`, `composition_transform`, `invert_displacement`, `gauss_smoothing`, `linear_elasticity`
- **Voxel sizes and fields of view:** `resample`, `resample_displacement`, `resample_velocity`, `center_of_mass`, `align_centers`, `crop_to_overlap`, `window_intensity`

Enzyme.jl can differentiate through all the building blocks.
