from pathlib import Path

# TODO- add streaming capability for large files
def read_file(file:str, is_bytes=False) -> bool:
  path = Path(file)
  
  if not path.exists():
    raise FileNotFoundError(f"File {file} not found!")
  
  protocol = "r" if not is_bytes else "rb"
  with open(path, protocol) as f:
    content = f.read()
    
  return content
