import argparse
import cv2

from filters import ImageFilter
from pathlib import Path


def read_image(file_path: Path):
    if not file_path.exists():
        raise FileNotFoundError(f"Error: File '{file_path}' does not exist.")
    
    image = cv2.imread(file_path)
    if image is None:
        raise ValueError(f"Error: Unable to read file '{file_path}'. Format may not be supported.")
    return image


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Utility for applying image filters based on OpenCV and NumPy.")
    
    parser.add_argument('-i', '--input', required=True, type=Path, help="Path to the input image")
    parser.add_argument('-o', '--output', required=True, help="Path to save the output image")
    parser.add_argument('-f', '--filter', required=True, 
                        choices=['resize', 'grayscale', 'antique', 'fade', 'infrared', 'matte', 'noise', 'neon'], 
                        help="Filter type")
    
    parser.add_argument('--width', type=int, default=800, help="Width (for resize)")
    parser.add_argument('--height', type=int, default=600, help="Height (for resize)")
    parser.add_argument('--factor', type=float, default=0.6, help="Fade factor (0.0 - 1.0) for fade filter")
    parser.add_argument('--noise_in_noise', type=float, default=0.2, help="Noise parametr in Noise filter")
    parser.add_argument('--scratch_density', type=float, default=0.03, help="Scratch density parametr in Noise filter")
    parser.add_argument('--seed', type=int, default=42, help="Seed parametr in Noise filter")
    parser.add_argument('--gray-weights', type=float, nargs=3, default=(0.114, 0.587, 0.299),
                        metavar=('B', 'G', 'R'), help="Grayscale weights in BGR order")
    parser.add_argument('--vignette-strength', type=float, default=0.35, help="Antique vignette strength (0–1)")
    parser.add_argument('--vignette-radius', type=float, default=1.0, help="Antique vignette radius scale (> 0)")
    parser.add_argument('--infrared-strength', type=float, default=0.85, help="Infrared blend strength (0–1)")
    parser.add_argument('--infrared-noise', type=float, default=8.0, help="Infrared grain standard deviation")
    parser.add_argument('--matte-strength', type=float, default=1.0, help="White matte strength (0–1)")
    parser.add_argument('--matte-radius', type=float, default=1.0, help="Matte ellipse radius scale (> 0)")
    parser.add_argument('--sepia-strength', type=float, default=0.6, help="Sepia blend for the noise filter (0–1)")
    parser.add_argument('--line-width', type=float, default=1.0, help="Neon line width multiplier (> 0)")
    parser.add_argument('--glow-strength', type=float, default=1.0, help="Neon glow strength multiplier (>= 0)")
    
    
    return parser.parse_args()


def main():
    args = cli_argument_parser()
    
    try:
        image = read_image(args.input)
        
        kwargs = {}
        if args.filter == 'resize':
            kwargs = {'width': args.width, 'height': args.height}
        elif args.filter == 'grayscale':
            kwargs = {'weights': args.gray_weights}
        elif args.filter == 'antique':
            kwargs = {'vignette_strength': args.vignette_strength, 'vignette_radius': args.vignette_radius}
        elif args.filter == 'infrared':
            kwargs = {'strength': args.infrared_strength, 'noise': args.infrared_noise}
        elif args.filter == 'matte':
            kwargs = {'strength': args.matte_strength, 'radius': args.matte_radius}
        elif args.filter == 'fade':
            kwargs = {'fade_factor': args.factor}
        elif args.filter == 'noise':
            kwargs = {'noise': args.noise_in_noise, 
                      'scratch_density': args.scratch_density,
                      'seed': args.seed,
                      'sepia_strength': args.sepia_strength}
        elif args.filter == 'neon':
            kwargs = {'line_width': args.line_width, 'glow_strength': args.glow_strength}
            
        img_filter = ImageFilter.get_filter(args.filter, **kwargs)
        result = img_filter.apply_filter(image)
        
        cv2.imwrite(args.output, result)
        print(f"Success! Image processed with the '{args.filter}' filter and saved to '{args.output}'.")
        
    except Exception as e:
        print(f"An error occurred during processing: {e}")

if __name__ == "__main__":
    main()
