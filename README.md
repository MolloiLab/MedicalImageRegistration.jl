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

# (X, Y, Z) arrays of Float32 in HU, spacing in mm. On the processor, leave out CuArray.
with_contrast = PhysicalImage(CuArray(ct_1); spacing = (0.8f0, 0.8f0, 0.8f0))
without = PhysicalImage(CuArray(ct_2); spacing = (0.8f0, 0.8f0, 3.0f0))

motion = register_anatomy(with_contrast, without) # by the images alone

arteries = transform_points(motion, center_lines) # points in mm, 3 x n
labels = transform_labels(motion, label_map, with_contrast, without)
image = transform_image(motion, with_contrast, without) # the scan itself
```

Label maps of the heart, from any segmentation program, make the result more accurate. Put them on the same device as the scans:

```julia
motion = register_anatomy(with_contrast, without; moving_labels, static_labels)
```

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

motion = register_anatomy(with_contrast, without; loss = smooth_absolute)
```

The [guide](docs/guide.md) covers the other tools, the other losses, and exact CT numbers.

## What is inside

| Function | Use |
| :--- | :--- |
| `register_anatomy` | Two CT scans of one body, with or without contrast |
| `register` with `AffineRegistration` | Shift, turn, scale, and shear, in 2D and 3D |
| `register` with `SyNRegistration` | Smooth motion that can be inverted, in 3D |
| `register_clinical` | Scans with different voxel sizes, with CT numbers kept as they are |
| `volume_change` | Where the motion stretches, and whether it folds |

## Credits

The affine and SyN code follows [torchreg](https://github.com/codingfisch/torchreg). The pictures show simulated scans of bodies made from [ImageCAS](https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT) (Apache 2.0) and ImageCAS-X (CC BY 4.0).
