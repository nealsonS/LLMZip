from .core.compressor_decompressor import compressor, decompressor
from .core.mapper import map_function, demap_function
from .core.io import read_file
from .core.utils import bits_to_bytes, bytes_to_bits

from . import config

import argparse
from pathlib import Path

def cli():
  parser = argparse.ArgumentParser(
    prog="LLM Text Compressor CLI Tool",
  )
  parser.add_argument("-x","--extract",help="flag: extract file", action=argparse.BooleanOptionalAction, default=False)
  parser.add_argument("-c","--compress",help="flag: compress file", action=argparse.BooleanOptionalAction, default=False)

  parser.add_argument("-f", "--file", help="path of file to compress/decompress (usually .txt files)")
  parser.add_argument("-l", "--llm", help="name of llm to compress with (usually .bin files)")

  # TODO- add compression ratio results
  parser.add_argument("--results", help="(TODO) flag: show compression ratios",action=argparse.BooleanOptionalAction, default=False)

  # TODO- add compression times!
  parser.add_argument("--time", help="(TODO) flag: show compression/decompression time",action=argparse.BooleanOptionalAction, default=False)

  parser.add_argument("-o", "--output", help="path of output file")

  args = parser.parse_args()

  if not args.file:
    raise ValueError("No file inputted!")

  if args.compress and args.extract:
    raise ValueError("Extract flag and Compress flag cannot be both True")

  if not (args.compress or args.extract):
    raise ValueError("Please select to compress or to extract")

  if Path(args.output).exists():
    raise FileExistsError(f"{args.output} already exists!")

  if args.compress:
    text = read_file(args.file, is_bytes=False)
    compressed = compressor(sentence=text, threshold=config.threshold, llm=args.llm, lookback=config.lookback)
    bitstring = map_function([[';'], compressed, [';']], config.number_of_bits, config.num_special_tokens, config.unicode_size)
    bytes_data = bits_to_bytes(bitstring)
    
    with open(args.output, "wb") as f:
      f.write(bytes_data)
    
  if args.extract:
    bytes_data = read_file(args.file, is_bytes=True)
    bitstring = bytes_to_bits(bytes_data)
    decoded = demap_function(bitstring, config.number_of_bits, config.num_special_tokens, config.unicode_size)
    decoded = decoded[1]
    decompressed = decompressor(token_list=decoded, threshold=config.threshold, llm=args.llm, lookback=config.lookback)
    with open(args.output, "w") as f:
      f.write(decompressed)