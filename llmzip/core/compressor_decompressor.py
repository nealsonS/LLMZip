
import string
import re
from collections import deque, defaultdict
from tqdm import tqdm

from .utils import ispunctuation

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"

def split_string_with_delimiters(s):
    """
    s = "I spoke; t\to hi-m. 2 3 fiv e\n\n6" -> ['I', ' ', 'spoke', '𝠀', ';', ' ', 't', '\t', 'o', ' ', 'hi', '𝠀', '-', '𝠀', 'm', '𝠀', '.', ' ', '2', ' ', '3', ' ', 'fiv', ' ', 'e', '\n', '\n', '6']
    """
    # Define delimiters as whitespace, newlines, tabs, and punctuation
    delimiters = [' ', '\t', '\n'] + list(string.punctuation) + [chr(x) for x in range(0x2000, 0x2070)]
    # Create a regex pattern for these delimiters
    pattern = f"({'|'.join(map(re.escape, delimiters))})"
    # Split the string by the pattern
    tokens = list(filter(None, re.split(pattern, s)))

    # New list to store result with added semicolons where needed
    result = []

    for i, token in enumerate(tokens):
        # Append the current token to the result
        result.append(token)

        # Check if the current token is a word and the next token is punctuation
        if i < len(tokens) - 1:
            next_token = tokens[i + 1]
            if (token.isalnum() and ispunctuation(next_token)) or (ispunctuation(token) and next_token.isalnum()) or (ispunctuation(token) and ispunctuation(next_token)):
                # Insert a semicolon between word and punctuation
                result.append(chr(0x1d800))

    return result

def decode(tokenizer, pred_idx, top_clean):
    ignore_tokens = list(string.punctuation) + ['[PAD]']
    tokens = []
    for w in pred_idx:
        token = ''.join(tokenizer.decode([w]).split())
        if token not in ignore_tokens:
            tokens.append(token.replace('##', ''))
    return tokens[:top_clean]

def encode(tokenizer, text_sentence, add_special_tokens=True):
    if len(text_sentence.strip()) == 0:
        return torch.tensor([])
    input_ids = torch.tensor([tokenizer.encode(text_sentence, add_special_tokens=add_special_tokens)]).to(device)
    return input_ids

def encode_pad_truncate(tokenizer, text_sentence, lookback=3, add_special_tokens=True):
    input_ids = tokenizer.encode_plus(text_sentence,
                max_length = lookback,
                padding='max_length',
                truncation=True,
                add_special_tokens=add_special_tokens,
                                      return_tensors='pt')['input_ids'].to(device)
    return input_ids

def join(lst):
    """
    Join tokens into a single string, handling rank tokens specially.

    Args:
        lst (list): List of tokens to join

    Returns:
        str: Joined string
    """
    text = ''
    # print(lst)
    for token in lst:
        if token == chr(0x1d800):
          continue
        elif token.isspace():
          text += ' '
        elif token in string.punctuation:
            text += token
        else:
            text +=  token
    text = re.sub(r'\s\s+', ' ', text)
    return text.strip()

def get_words_len(lst, tokenizer):
    return sum(1 for x in lst if x != tokenizer.encode(' ')[0])

def pop_til_next_word(lst, tokenizer):
    lst.popleft()
    while len(lst) != 0 and lst[0] == tokenizer.encode(' ')[0]:
        lst.popleft()
    return lst

def get_all_predictions(text_sentence, tokenizer, model, threshold):
    """
    Get predictions from the model for the given text sentence.

    Args:
        text_sentence (str): Input text to get predictions for
        top_clean (int): Number of top predictions to return

    Returns:
        list: List of predicted tokens
    """
    d = deque([('', [['']])])


    # Check for empty input
    if get_words_len(text_sentence, tokenizer) == 0:
        return []
    # Encode the input text
    input_ids = text_sentence[0].copy()
    if len(input_ids) == 0:
        d.append(('', [['']]))
        return d

    # Converting deque to tensor
    context = torch.tensor(input_ids, device=device).unsqueeze(0)
    
    # Get predictions from the model
    with torch.no_grad():
        outputs = model(context)
        predictions = outputs.logits

    # Get the predictions for the last token
    last_token_predictions = predictions[0, -1, :]

    # Get top k indices
    top_indices = last_token_predictions.topk(min(last_token_predictions.numel(),threshold)).indices.tolist()
    
    # Decode predictions
    context = ''
    for ele in input_ids:
      context += tokenizer.decode([ele])
    d.append((context, [[tokenizer.decode(index) for index in top_indices]]))
    return d

def batch_get_all_predictions(context_windows, threshold, model, tokenizer):
  temp_context_window = []
  for context_window in context_windows:
    temp_deque = deque()
    for i, token in enumerate(context_window):
      if (i == 0 or i == len(context_window) - 1) and token == tokenizer.encode(' ')[0]:
        continue
      temp_deque.append(token)
    temp_context_window.append(temp_deque)
  context_windows = temp_context_window

  d = deque([('', [['']])])
  if len(context_windows) == 0:
    return []
  new_context_windows = []
  for context_window in context_windows:
    new_context_window = []
    idx = 0
    while idx < len(context_window):
      token = context_window[idx]
      if token == tokenizer.encode(' ')[0] and idx != len(context_window) - 1:
        new_context_window.extend(tokenizer.encode(f' {tokenizer.decode([context_window[idx + 1]])}'))
        idx += 2
      else:
        new_context_window.append(token)
        idx += 1
    new_context_windows.append(new_context_window)


  for new_context_window in new_context_windows:
    indices_list = []
    new_context_window = torch.tensor(new_context_window, device=device).unsqueeze(0)
    with torch.no_grad():
      logits = model(new_context_window).logits
    last_token_predictions = logits[-1, :]
    top_k = min(threshold, last_token_predictions.size(-1))
    top_indices = last_token_predictions.topk(top_k).indices.tolist()
    temp_indices_list = []
    temp_indices_list = []
    for indices in top_indices:
      temp_indices_list.append(tokenizer.decode([indices]))
    indices_list.append(temp_indices_list)

    d.append((tokenizer.decode(new_context_window), indices_list))
  return d

def get_word_indices_from_context(tokenizer, context):
  """
  Get each (going to be predicted) word's index in the encoded context

  Args:
      tokenizer: The huggingface tokenizer
      context: The context list of words

  Returns:
      list: Compressed tokens where predictable words are replaced with their ranks
  """
  word_indices = []
  encode_index = 0
  num_tokens = 0
  for i in tqdm(range(len(context))):
    token = context[i]
    if token == chr(0x1d800):
      continue

    if not token.isspace():
      encode_index += num_tokens
      word_indices.append(encode_index)

      # get word encoding length
      word_to_encode = token
      if i>0:
        if context[i-1].isspace():
          word_to_encode = " "+word_to_encode # spaces before words causes different encoding length
      num_tokens = encode(tokenizer, word_to_encode, add_special_tokens=True).shape[1]
  return word_indices

def encode_per_token(lst, tokenizer):
  encoded = []
  token_indices = []
  add_space = False
  j = 0
  for i in range(len(lst)):
    token = lst[i]
    if token.isspace():
      j += 1
      add_space = True
      continue
    if token == chr(0x1d800):
      j += 1
      add_space = False
      continue
    if add_space:
      encoded.extend(tokenizer.encode(' '))
    tokens = tokenizer.encode(token)
    if tokenizer.bos_token_id in encoded:
      tokens = [t for t in tokens if t != tokenizer.bos_token_id]
    token_indices.extend(list(range(j, j + len(tokens))))
    j += len(tokens)
    encoded.extend(tokens)
    add_space = False
  return encoded, token_indices

def subword_process_string(lst, tokenizer):
  new_string = []
  for i in range(len(lst)):
    token = lst[i]
    if token.isspace() or token == chr(0x1d800):
      new_string.append(token)
    else:
      subtokens = [tokenizer.decode(x) for x in tokenizer.encode(token)]
      for i, x in enumerate(subtokens):
        new_string.append(x)
        if i != len(subtokens) - 1:
          new_string.append(chr(0x1d800))
  return new_string

def compressor(sentence, lookback=7, threshold=100, llm='gpt2'):
    """
    Compress text by replacing predictable words with their ranks.

    Args:
        sentence (string): List of tokens to compress
        lookback (int): Number of previous tokens to use for context
        threshold (int): Maximum rank to consider for compression

    Strategy:
    1. Combine multiple newline,tabs,whitespaces from input_list -> context
    2. Get ith locations of each word in the encoding
    3. Encode the context; tokenize each token
    4. Make lookback from context of `lookback` size
    5. Batch get predictions
    6. Query only on EVERY next word (not subtokens) from the predictions
    Returns:
        list: Compressed tokens where predictable words are replaced with their ranks
    """
    # Load the GPT-2 tokenizer and model
    pretrained_model = llm
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model, use_fast=True)
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = 'left'
    tokenizer.padding_side = 'left'
    tokenizer.add_bos_token = False
    model = AutoModelForCausalLM.from_pretrained(pretrained_model)
    model = model.to(device)



    input_list = split_string_with_delimiters(sentence)
    compressed = []
    stats = defaultdict(int)
    context = []
    context_windows = []
    context_q = deque([])
    predictions = []

    # 1. combine multiple newline,tabs,whitespaces from input_list -> context
    for i in tqdm(range(len(input_list))):
      if input_list[i].isspace():
          if len(input_list) > 0 and input_list[i - 1][-1] == input_list[i]:
            context[-1] += input_list[i]
          else:
            context.append(input_list[i])
      else:
        context.append(input_list[i])

    # 3. encode context PER token
    encoded, token_indices = encode_per_token(context, tokenizer=tokenizer)

    new_input_list = subword_process_string(context, tokenizer)
    add_space = False
    for i in tqdm(range(len(new_input_list))):
        # Get context from previous tokens
        if new_input_list[i] == chr(0x1d800):
          compressed.append(';')
          add_space = False
        elif new_input_list[i].isspace():
          compressed.append(new_input_list[i])
          add_space = True
        else:
          # get prediction here
          if len(context_q) != 0:
            token_pred = get_all_predictions([context_q], threshold=threshold, model=model, tokenizer=tokenizer)
          else:
            if add_space:
               context_q.extend(tokenizer.encode(' '))
            compressed.append(f"<{new_input_list[i]}>")
            context_q.extend(tokenizer.encode(new_input_list[i]))
            continue
            #
          curr_token = new_input_list[i]
          try:
              rank = token_pred[1][1][0].index(curr_token)
              if rank < threshold:
                  compressed.append(rank)
                  stats['compressed'] += 1
              else:
                  compressed.append(f'<{new_input_list[i]}>')
                  stats['rank_too_high'] += 1
          except ValueError:
              compressed.append(f'<{new_input_list[i]}>')
              stats['not_predicted'] += 1
          if add_space:
            context_q.extend(tokenizer.encode(' '))
          context_q.extend(tokenizer.encode(new_input_list[i]))
          if get_words_len(context_q, tokenizer) > lookback:
            pop_til_next_word(context_q, tokenizer)
          add_space = False
        if get_words_len(context_q, tokenizer) > lookback:
            pop_til_next_word(context_q, tokenizer)
    return compressed

def decompressor_join(lst):
    """
    Join tokens into a single string, handling rank tokens specially.

    Args:
        lst (list): List of tokens to join

    Returns:
        str: Joined string
    """
    text = ''
    for token in lst:
        if token == chr(0x1d800):
          continue
        elif token in string.punctuation:
            text += token
        else:
            text +=  token
    return text.strip()


def decompressor(token_list, lookback=3, threshold=100, llm='gpt2'):
    '''
    token_list: list of tokens
    '''

    # Load the GPT-2 tokenizer and model
    pretrained_model = llm
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model, use_fast=True)
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = 'left'
    tokenizer.padding_side = 'left'
    tokenizer.add_bos_token = False
    model = AutoModelForCausalLM.from_pretrained(pretrained_model)
    model = model.to(device)

    decompressed = []
    context = []
    context_q = deque([])
    compressed = token_list
    add_space = False
    print('Decompressor')
    for i in tqdm(range(len(compressed))):
      if isinstance(compressed[i], str) and compressed[i].isspace():
        decompressed.append(compressed[i])
        add_space = True
      elif compressed[i] == ';':
        decompressed.append(chr(0x1d800))
        add_space = False
      elif isinstance(compressed[i], int):
        prediction = get_all_predictions([context_q], threshold=threshold, model=model, tokenizer=tokenizer)
        if add_space:
          context_q.extend(tokenizer.encode(" "))
        word = prediction[1][1][0][compressed[i]].strip()
        context_q.extend(tokenizer.encode(word))
        decompressed.append(word)
        add_space = False
      else:
        if add_space:
          context_q.extend(tokenizer.encode(" "))
        context_q.extend(tokenizer.encode(compressed[i][1:-1]))
        decompressed.append(compressed[i][1:-1])
        add_space = False
      if get_words_len(context_q, tokenizer) > lookback:
        pop_til_next_word(context_q, tokenizer)

    return decompressor_join(decompressed)