<div align="center">

<h1 align="center">MedicalImageRegistration.jl</h1>

<p><strong>Line up two scans of the same body, even when only one has contrast.</strong></p>

<p>
<a href="https://github.com/MolloiLab/MedicalImageRegistration.jl/actions/workflows/CI.yml"><img src="https://github.com/MolloiLab/MedicalImageRegistration.jl/actions/workflows/CI.yml/badge.svg?branch=main" alt="CI"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

<img src="docs/assets/heart.gif" alt="Heart chambers and coronary arteries move from a CT scan with contrast onto a scan without contrast" width="940">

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

## Which function do I use?

**To measure CT numbers, move the labels and never the scan.** Make the scan that you measure the `static` one. Its voxels are not touched, so every CT number stays exactly as the scanner made it.

```julia
arteries = transform_labels(motion, artery_labels, moving, static) # on the voxels of `static`
values = static.data[vec(arteries .> 0)]                           # original CT numbers
```

| I want to | Use | CT numbers |
| :--- | :--- | :--- |
| Measure: calcium score, mean HU, volume, noise | `transform_labels`, then measure on `static` | **Original** |
| Carry center lines or landmarks | `transform_points` | Not used |
| Look at both scans side by side | `transform_image` | Averaged, for viewing only |
| Move the scan and keep its CT values | `transform_image(...; interpolation = :nearest)` | Original values, but voxels can be repeated or lost |
| See where the body stretched | `volume_change` | Not used |

In a test with simulated calcium in 3 mm slices, `transform_image` changed the Agatston score by up to 12% and lowered the highest CT number by 12% on average. With `:nearest`, the score changed by up to 2.4%. When the labels are moved instead, no CT number changes.

Carried labels can be 2 to 3 mm off, so leave a small margin around thin structures such as arteries.

## How well does it work?

<div align="center"><img src="docs/assets/patients.png" alt="Coronary arteries of four simulated patients before and after registration" width="940"></div>

Red is where the arteries were carried, and yellow is where they really are. The scans are simulated, so the true motion is known. The heart was squeezed by 10 mm here.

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
smooth_absolute(moved, static) = sum(sqrt.((moved .- static).^2 .+ 0.01f0)) / length(moved)

motion = register_anatomy(moving, static; loss = smooth_absolute)
```

The [guide](docs/guide.md) covers the other tools, the other losses, and CT scans in practice.

## All registrations

| Function | Use |
| :--- | :--- |
| `register_anatomy` | Two CT scans of one body, with or without contrast |
| `register` with `AffineRegistration` | Shift, turn, scale, and shear, in 2D and 3D |
| `register` with `SyNRegistration` | Smooth motion that can be inverted, in 3D |
| `register_clinical` | Scans with different voxel sizes, by shift, turn, scale, and shear or by smooth motion |

## Credits

The affine and SyN code follows [torchreg](https://github.com/codingfisch/torchreg). The pictures show simulated scans of bodies made from [ImageCAS](https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT) (Apache 2.0) and ImageCAS-X (CC BY 4.0).
