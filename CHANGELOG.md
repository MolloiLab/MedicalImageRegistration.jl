# Changelog

## [Unreleased]

## [0.2.0](https://github.com/MolloiLab/MedicalImageRegistration.jl/compare/v0.1.2...v0.2.0) (2026-12-30)

### Breaking

* Enzyme is the only source of gradients. Mooncake and its rules are gone: call `loss_and_gradient`, or Enzyme itself.
* `SyNRegistration` gives different, correct results, because of the fixes below.
* `register_clinical`, `transform_clinical`, and `transform_clinical_inverse` are gone. They returned the scan on the wrong voxels and without the shift between the centers of mass, so do not use their results from earlier versions. Use `register_anatomy`.

### Added

* `register_anatomy`: the motion between two CT scans of one body with different contrast, in mm, with label maps or by the images alone.
* `transform_points`, `transform_labels`, `transform_image`, and `volume_change` for the motion it finds.
* Any loss written as plain Julia works, on the CPU and the GPU.
* `inv` turns the motion around, so one registration serves both directions.
* `transform_image` moves maps such as blood flow, and leaves missing values (`NaN`) out of the average.
* `transform_image` takes `interpolation = :nearest`, which gives only original CT numbers.
* Scans that do not overlap in mm start at their middles, with a warning.

### Fixed

* `Int16` scans no longer round the voxel size, and scans of two number types can be registered.
* Missing values (`NaN`) no longer spoil `register_anatomy`.
* The deformable registration ignored the chosen loss and always used the mean squared difference.
* The gradient of its velocity and of its elasticity were wrong, and the midpoint term was missing.
* `transform` applied only half of the motion.
* The gradient of `invert_displacement` was wrong on Julia 1.11 with several threads.

## [0.1.2](https://github.com/MolloiLab/MedicalImageRegistration.jl/compare/v0.1.1...v0.1.2) (2026-11-13)


### Bug Fixes

* allow AcceleratedKernels 0.5 ([#2](https://github.com/MolloiLab/MedicalImageRegistration.jl/issues/2)) ([6ddf312](https://github.com/MolloiLab/MedicalImageRegistration.jl/commit/6ddf3125cb7e5c2759241ac6960a933e125119c6))

## [0.1.1](https://github.com/MolloiLab/MedicalImageRegistration.jl/compare/v0.1.0...v0.1.1) (2026-04-07)


### Bug Fixes

* add dice_loss backward pass for affine registration ([e470800](https://github.com/MolloiLab/MedicalImageRegistration.jl/commit/e47080099aeaa992d25681f46a6b51539c3833c9))
