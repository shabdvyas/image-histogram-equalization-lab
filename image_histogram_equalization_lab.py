"""Histogram equalisation for grayscale images, from scratch.

A washed-out image uses only a narrow band of gray levels.
Equalisation remaps intensities through the cumulative
distribution function so the histogram spreads across the full
0-255 range, revealing detail hidden in shadows and highlights.
"""

import math
from collections import Counter


def histogram(image, levels=256):
    """Count how many pixels hold each intensity level."""
    counts = [0] * levels
    for row in image:
        for pixel in row:
            counts[pixel] += 1
    return counts


def cumulative_distribution(counts):
    """Normalised CDF: fraction of pixels at or below each level."""
    total = sum(counts)
    cdf, running = [], 0
    for count in counts:
        running += count
        cdf.append(running / total)
    return cdf


def equalisation_map(image, levels=256):
    """Build the intensity mapping old level -> new level."""
    counts = histogram(image, levels)
    cdf = cumulative_distribution(counts)
    # Ignore empty dark levels when finding the CDF minimum.
    cdf_min = next(value for value in cdf if value > 0)
    mapping = []
    for value in cdf:
        if value == 0:
            mapping.append(0)
        else:
            mapping.append(round((value - cdf_min) / (1 - cdf_min)
                                 * (levels - 1)))
    return mapping


def equalise(image):
    """Apply histogram equalisation and return the new image."""
    mapping = equalisation_map(image)
    return [[mapping[pixel] for pixel in row] for row in image]


def contrast_stats(image):
    """Mean, standard deviation and dynamic range of an image."""
    pixels = [pixel for row in image for pixel in row]
    mean = sum(pixels) / len(pixels)
    variance = sum((p - mean) ** 2 for p in pixels) / len(pixels)
    return {"mean": mean, "std": math.sqrt(variance),
            "min": min(pixels), "max": max(pixels),
            "range": max(pixels) - min(pixels)}


def entropy(image):
    """Shannon entropy of the intensity distribution, in bits."""
    counts = histogram(image)
    total = sum(counts)
    return -sum((c / total) * math.log2(c / total)
                for c in counts if c > 0)


def render_ascii(image, width=40):
    """Render a grayscale image as ASCII brightness characters."""
    ramp = " .:-=+*#%@"
    height = len(image)
    step_x = max(1, len(image[0]) // width)
    step_y = max(1, height // 18)
    lines = []
    for y in range(0, height, step_y):
        line = ""
        for x in range(0, len(image[0]), step_x):
            block = [image[yy][xx]
                     for yy in range(y, min(y + step_y, height))
                     for xx in range(x, min(x + step_x, len(image[0])))]
            brightness = sum(block) / len(block)
            line += ramp[min(len(ramp) - 1, int(brightness / 256 * len(ramp)))]
        lines.append(line)
    return "\n".join(lines)


def demo_image(size=48):
    """A low-contrast synthetic scene: gradient sky, sun and hills."""
    image = []
    for y in range(size):
        row = []
        for x in range(size):
            sky = 90 + y  # narrow band: poor contrast on purpose
            sun = 45 if (x - 34) ** 2 + (y - 12) ** 2 < 36 else 0
            hill = 25 if y > 30 + 6 * math.sin(x / 7) else 0
            row.append(min(255, sky + sun - hill))
        image.append(row)
    return image


def main():
    image = demo_image()
    enhanced = equalise(image)
    print("Image Histogram Equalization Lab")
    print("=" * 40)
    for name, img in (("original", image), ("equalised", enhanced)):
        stats = contrast_stats(img)
        print(f"{name:10s} mean={stats['mean']:6.1f} std={stats['std']:5.1f} "
              f"range={stats['min']}-{stats['max']} entropy={entropy(img):.2f} bits")
    print("\nOriginal:")
    print(render_ascii(image))
    print("\nEqualised:")
    print(render_ascii(enhanced))


if __name__ == "__main__":
    main()
