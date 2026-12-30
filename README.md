<div align="center">

<h1 align="center">MedicalImageRegistration.jl</h1>

<p><strong>Line up two scans of the same body, even when only one has contrast.</strong></p>

<p>
<a href="https://github.com/MolloiLab/MedicalImageRegistration.jl/actions/workflows/CI.yml"><img src="https://github.com/MolloiLab/MedicalImageRegistration.jl/actions/workflows/CI.yml/badge.svg?branch=main" alt="CI"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

<img src="docs/assets/two_scans.gif" alt="Heart chambers and coronary arteries move from a CT scan with contrast onto a scan without contrast" width="940">

</div>

Coronary arteries are easy to see in a CT scan with contrast and hard to see without it. Between the two scans the heart beats and the patient breathes, so the arteries are no longer in the same place. This package finds that motion and carries labels, points, and images from one scan to the other, on the CPU or the GPU.

The animation plays the motion that the package found for one simulated patient, from none to all of it.

## Quick start

```julia
using Pkg
Pkg.add("MedicalImageRegistration")
```

```julia
using MedicalImageRegistration
using CUDA # optional, for an NVIDIA GPU

# (X, Y, Z) arrays in HU, spacing in mm. Without a GPU, leave out CuArray.
moving = PhysicalImage(CuArray(with_contrast); spacing = (0.8, 0.8, 0.8))
static = PhysicalImage(CuArray(without_contrast); spacing = (0.8, 0.8, 3.0))

motion = register_anatomy(moving, static)
```

Label maps of the heart, from any segmentation program, make the result more accurate:

```julia
motion = register_anatomy(moving, static; moving_labels, static_labels)
```

## What do I move?

| | |
| :---: | :---: |
| <img src="docs/assets/labels.png" alt="Heart labels go from the moving scan to the static scan, which stays as it is" width="440"><br>One scan is measured | <img src="docs/assets/reserve.png" alt="Rest flow and stress flow are divided, with and without registration" width="440"><br>Two scans are compared |
| <img src="docs/assets/values.png" alt="One plaque before and after its scan is moved" width="440"><br>What moving does to CT numbers | <img src="docs/assets/four_patients.png" alt="Coronary arteries of four simulated patients before and after registration" width="440"><br>Four patients, before and after |

| I want to | Move | With |
| :--- | :--- | :--- |
| Score calcium, or measure HU, volume, or noise | **The labels.** Measure on the scan itself | `transform_labels` |
| Compare rest and stress in a region | **The labels.** Measure each scan on its own voxels | `transform_labels` |
| Compare rest and stress in every voxel | **The map**, made on its own scan first | `transform_image` |
| Subtract two scans, or look at both | **One scan** | `transform_image` |
| Follow center lines or landmarks | **The points** | `transform_points` |

### One scan is measured

Make the scan that you measure the `static` one. Its voxels are never touched, so every CT number stays as the scanner made it.

```julia
arteries = transform_labels(motion, artery_labels) # now on the voxels of `static`
values = static.data[vec(arteries .> 0)]           # original CT numbers
```

Carried labels can be 2 to 3 mm off, so leave a small margin around thin arteries.

### Two scans are compared

Coronary flow reserve is stress flow divided by rest flow, so the CT numbers of both scans count. Compute each flow map on its own scan first. Then there are two ways:

```julia
using Statistics

motion = register_anatomy(rest, stress)
average(flow, region) = mean(filter(!isnan, flow[region])) # maps are NaN outside the muscle

# In a region: no map is moved. This is the most exact way.
stress_regions = transform_labels(motion, rest_regions)
reserve = average(stress_flow, stress_regions .== 1) /
    average(rest_flow, rest_regions .== 1)

# In every voxel: one map is moved, once.
rest_moved = transform_image(motion, rest_flow; outside = NaN)
reserve_map = smooth(stress_flow) ./ smooth(rest_moved) # the same filter for both
```

In a simulated heart with known flow, the reserve of the worst region was off by 18% without registration and by 1.3% with it.

### When a scan itself has to move

`transform_image` averages neighboring voxels, which is right for subtraction and for viewing. It lowers noise and peaks: in simulated 3 mm slices, the highest CT number fell by 12% on average, and the Agatston score changed by up to 12%. With `interpolation = :nearest`, every value is an original one, and the score changed by up to 2.4%.

One registration works both ways: `inv(motion)` goes from `static` to `moving`.

## How well does it work?

The scans are simulated, so the true motion is known. In the pictures, red is where the arteries were carried, and yellow is where they really are.

| 16 simulated pairs, 4 patients | Coronary arteries<br>Dice / HD95 | Heart chambers and great vessels<br>Dice / HD95 |
| :--- | :---: | :---: |
| No registration | 0.02 / 16.0 mm | 0.53 / 12.7 mm |
| ANTs, images alone | 0.34 / 7.9 mm | 0.82 / 6.4 mm |
| ANTs, with label maps | 0.52 / 3.4 mm | 0.91 / 2.6 mm |
| **This package, images alone** | 0.59 / 3.2 mm | 0.92 / 2.4 mm |
| **This package, with label maps** | **0.62 / 2.4 mm** | **0.93 / 2.1 mm** |

The hearts were squeezed by 0 to 15 mm. None of these patients was used to choose the settings. The label maps had drawing errors on purpose, and both programs got the same ones. We chose the ANTs settings ourselves, so an expert may get more out of it.

## Your own loss

Write it as plain Julia. [Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl) finds the gradient, on the CPU and the GPU. The first GPU call with a new loss compiles for up to a minute.

```julia
smooth_absolute(moved, static) = sum(sqrt, (moved .- static).^2 .+ 0.01f0) / length(moved)

motion = register_anatomy(moving, static; loss = smooth_absolute)
```

## The whole API

| Function | Use |
| :--- | :--- |
| `PhysicalImage(array; spacing, origin)` | A CT scan: (X, Y, Z) in HU, spacing in mm |
| `register_anatomy(moving, static)` | The motion between two CT scans of one body |
| `transform_labels(motion, labels)` | Labels onto the static scan |
| `transform_points(motion, points)` | Points in mm, 3 x n |
| `transform_image(motion, image)` | The moving scan, or a map made from it, onto the static scan |
| `inv(motion)` | The same motion, the other way |
| `volume_change(motion)` | Where the body stretched. A value of 0 or less means that the motion folds |

For other images there are `AffineRegistration` (shift, turn, scale, and shear) and `SyNRegistration` (smooth motion). The [guide](docs/guide.md) explains them. [examples/heart.jl](examples/heart.jl) is a whole small program that needs no data.

## Credits

The affine and SyN code follows [torchreg](https://github.com/codingfisch/torchreg). The pictures show simulated scans and simulated flow, in bodies made from [ImageCAS](https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT) (Apache 2.0) and ImageCAS-X (CC BY 4.0).
