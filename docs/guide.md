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

## CT numbers

Registration never changes your two scans. CT numbers change only when a scan is moved onto other voxels, so measure before that step:

1. Make the scan that you measure the `static` one.
2. Carry labels or points onto it.
3. Measure on `static.data`.

To measure on the other scan, use `inv(motion)`. No second registration is needed.

### Rest and stress, or before and after

Here the CT numbers of both scans count. The order matters:

1. Compute flow, iodine, or density on each scan, on its own voxels.
2. For regions, carry the labels and divide the two means.
3. For a map, carry one map, once. Set voxels outside the muscle to `NaN` first. They are then left out of the average, so the muscle's edge keeps its values.
4. Smooth both maps with the same filter before you divide. Noise in the lower number of a ratio makes the ratio too high.

We tested this in 6 simulated pairs with a known flow reserve of 1.1 to 3.5, noise of 25% per voxel, and the motion found by `register_anatomy`:

| Way | Mean error of the reserve in a voxel |
| :--- | :---: |
| No registration | 0.28, and only 61% of the muscle overlaps |
| Map carried, not smoothed | 0.63 |
| Map carried with 0 instead of `NaN` outside | 0.36 |
| **Map carried with `NaN` outside, both smoothed** | **0.12** |

For regions, the error of the worst region was 18% on average without registration and 1.3% with carried labels.

A moved map gives values per voxel, such as flow per gram. A total, such as the mass of the muscle, must be measured on each scan itself, because the muscle can stretch between the two.

### Moving a scan

When a scan has to be moved, there are two choices:

| | `:linear` | `:nearest` |
| :--- | :--- | :--- |
| Function | `transform_image(motion, moving)` | `transform_image(motion, moving; interpolation = :nearest)` |
| New CT numbers | Yes, averages of neighbors | No |
| Noise | Lower than in the scan | As in the scan |
| Peaks and small plaques | Lower | Kept, unless the voxel is skipped |
| Good for | Viewing, subtraction | Methods that need original values |

We moved 20 simulated scans by about 1 mm and 3 degrees and measured them before and after. Each had 12 calcified plaques, voxels of 0.4 x 0.4 x 3 mm, and noise of 12 HU.

| Change after moving the scan | `:linear` | `:nearest` |
| :--- | :---: | :---: |
| Mean CT number of plain tissue | 0.0 HU | 0.0 HU |
| Noise | -44% | 0% |
| Highest CT number | -12% (at most -32%) | 0% |
| Agatston score | -4% (from -12% to +7%) | 0% (from -1% to +2%) |

The noise here was independent from voxel to voxel. Real CT noise is smoother, so it drops less.

The mean CT number of a large, even region is safe either way. Noise, texture, peaks, small objects, and anything with a threshold are not.

`AffineRegistration` and `SyNRegistration` have the same choice, and `:nearest` is not the default there:

```julia
moved = register(affine, moving, static; final_interpolation = :nearest)
issubset(Set(moved), Set(moving)) # true
```

`register_clinical` uses `:nearest` by default.

CT numbers in the lung change with every breath, because air enters. No choice of interpolation changes that, so compare lung density between two scans with care. `volume_change` shows where the lung stretched.

## CT scans in practice

- **Direction.** Both arrays must run the same way along X, Y, and Z. Flip or permute one of them first if they do not. Tilted scans must be straightened first.
- **Spacing and origin.** Give both in mm. With label maps, or when the scans do not overlap in mm, the origin is not needed.
- **Integers.** `Int16` scans become `Float32`, which holds every CT number exactly.
- **Outside the scan circle.** Values such as -3024 count as air in the fit. Metal counts as bright tissue, and missing values (`NaN`) as air.
- **Thick slices.** Every static voxel takes the label that fills most of it, so a thin artery can vanish in a thick slice. Widen the labels first, or carry points.
- **Check the result.** Look at the carried labels on the scan. `minimum(volume_change(motion))` must be above 0, or the motion folds.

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
