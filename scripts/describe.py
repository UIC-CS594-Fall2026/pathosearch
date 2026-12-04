import argparse
import json
from pathosearch.graph import SearchGraph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image')
    parser.add_argument('--text')
    parser.add_argument('--organ')
    parser.add_argument('--source')
    parser.add_argument('--top-k', type=int, default=8)
    args = parser.parse_args()
    output = SearchGraph().search(image_path=args.image, text=args.text, organ=args.organ, source=args.source, top_k=args.top_k, generate=True)
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
