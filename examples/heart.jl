# Two CT scans of one simulated heart, and the two ways to use the motion between them.
# It needs no data and no GPU: julia --project=. -t auto examples/heart.jl
using LinearAlgebra, Random, Statistics
using MedicalImageRegistration

# ---- a heart in mm: a chamber of blood, a wall of muscle, fat, and lung around it
const CENTER = [40.0, 42, 38]
radius(x) = norm((x - CENTER) ./ [1, 0.95, 1.25])
muscle(x) = 16 < radius(x) < 26
hu(x, blood, wall) = radius(x) < 16 ? blood : muscle(x) ? wall : radius(x) < 34 ? -95 : -820

# where a point of the second scan was during the first one: turned, shifted, and squeezed
function moved(x)
    turn = [cosd(5) -sind(5) 0; sind(5) cosd(5) 0; 0 0 1]
    y = turn * (x - CENTER) + [5, -4, 6]
    return CENTER + y + 0.12 * y * exp(-sum(abs2, y ./ 30))
end

# ---- the first scan has contrast and labels, the second has thicker slices and no contrast
rng = Xoshiro(1)
places(n, spacing) = [collect((Tuple(c) .- 1) .* spacing) for c in CartesianIndices(n)]
first_places = places((85, 87, 81), (1.0, 1.0, 1.0))
second_places = moved.(places((85, 87, 27), (1.0, 1.0, 3.0)))
scan(x, blood, wall) = round.(Int16, hu.(x, blood, wall) .+ 12 .* randn(rng, size(x)))

moving = PhysicalImage(scan(first_places, 380, 100); spacing = (1, 1, 1))
static = PhysicalImage(scan(second_places, 42, 48); spacing = (1, 1, 3))
wall = UInt8.(muscle.(first_places))
true_wall = muscle.(second_places)

motion = register_anatomy(moving, static)
minimum(volume_change(motion)) > 0 || error("the motion folds")

# ---- 1. one scan is measured: move the labels, and leave the scan as it is
carried = transform_labels(motion, wall) .== 1
dice(a, b) = 2 * count(a .& b) / (count(a) + count(b))
values = static.data[vec(carried)]
println("wall of the heart: Dice ", round(dice(carried, true_wall); digits = 2))
println(
    "mean CT number there: ",
    round(mean(values); digits = 1),
    " HU, and the truth is 48 HU",
)

# ---- 2. two scans are compared: a map from each scan, then one map is moved, once
rest_flow = ifelse.(wall .== 1, 1.0f0, NaN32)
stress_flow = ifelse.(true_wall, 3.0f0, NaN32)
average(flow, region) = mean(filter(!isnan, flow[region]))
by_region = average(stress_flow, carried) / average(rest_flow, wall .== 1)
by_voxel = stress_flow ./ transform_image(motion, rest_flow; outside = NaN)
println(
    "flow reserve: ",
    by_region,
    " in the region, ",
    mean(filter(!isnan, by_voxel)),
    " by voxel",
)
