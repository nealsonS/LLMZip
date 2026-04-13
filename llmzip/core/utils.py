import random
import re
import string
import math

# Helper Functions
def get_special_char(unicode_size, number_of_bits):
    return convert_number_to_binary((1 << unicode_size) - 1 - (1 << (22 - number_of_bits)), number_of_bits)

def is_all_same_chars(st, ch):
    return st.replace(ch, '') == ''

def split_string_with_delimiters(s, delimiters):
    pattern = f"({'|'.join(map(re.escape, delimiters))})"

    return list(filter(None, re.split(pattern, s)))

list_delimiters = [' ', '\t', '\n'] + list(string.punctuation)
list_delimiters.remove('-')
special_characters = ['\\', '<', '[', ';', ']', '>']

def flatten(arg):
    if not isinstance(arg, list): # if not list
        return [arg]
    return [x for sub in arg for x in flatten(sub)]

def compress(st, token_threshold, p):
    tokens = split_string_with_delimiters(st, list_delimiters)
    new_tokens = []
    for token in tokens:
        if token in [' ', '\n', '\t']:
            if len(new_tokens) > 0:
                last_token = new_tokens[-1]
                if type(last_token) == type(' ') and last_token[-1] == token:
                    new_token = last_token + token
                    del new_tokens[-1]
                else:
                    new_token = token
            else:
                new_token = token
            new_tokens.append(new_token)
        else:
            if len(new_tokens) > 0 and not str(new_tokens[-1]).isspace():
                new_tokens.append(';')
            if random.random() < p:
                for ch in special_characters:
                    token = token.replace(ch, '\\' + ch)
                new_tokens.append(f'<{token}>')
            else:
                new_tokens.append(math.floor(min([random.random() * token_threshold for _ in range(10)])))
    return new_tokens

def split_context(st_lst):
    context_start = False
    is_escaped = False
    contexts = ['']
    for tok in split_string_with_delimiters(st_lst, ['\\', '[', ']']):
        if tok == '\\':
            if context_start:
                if is_escaped:
                    contexts[-1].append('\\\\')
                is_escaped = (not is_escaped)
            else:
                raise ValueError('Backslash outside context window')
        elif tok == '[':
            if context_start:
                raise ValueError('Nested context window')
            elif is_escaped:
                contexts[-1] += '['
                is_escaped = False
            else:
                contexts.append('')
                context_start = True
        elif tok == ']':
            if is_escaped:
                contexts[-1] += ']'
                is_escaped = False
            elif context_start:
                contexts.append('')
                context_start = False
            else:
                raise ValueError('Unopened context window')
        elif tok.isspace():
            if is_escaped:
                raise ValueError('Escaped characters')
            else:
                contexts[-1] += tok
        elif is_escaped:
            raise ValueError('Escaped characters')
        elif not context_start:
            raise ValueError('Characters out of context')
        else:
            contexts[-1] += tok
    return contexts

def compress_full(st, token_threshold, p):
    lst = [compress(s, token_threshold, p) for s in split_context(st)]
    for i in range(0, len(lst), 2):
        if lst[i] == []:
            lst[i] = [';']
    return lst

def convert_number_to_binary(num, number_of_bits = -1):
    if number_of_bits == -1:
        return "{0:b}".format(num)
    mapping_str = f'{{0:0{number_of_bits}b}}'
    return mapping_str.format(num)

def convert_number_to_binary_multiple(num, number_of_bits):
    lst = []
    while num > 0:
        lst.insert(0, convert_number_to_binary(num % (1 << number_of_bits), number_of_bits))
        num //= (1 << number_of_bits)
    return lst

def convert_binary_to_num(st):
    return int(st, 2)

def embed_multi_whitespace(num_whitespace, ch, number_of_bits, ch_num, append_num, thresh = 0):
    st = ''
    if num_whitespace[ch] > thresh:
        st += convert_number_to_binary(ch_num, number_of_bits)
        num_lst = convert_number_to_binary_multiple(num_whitespace[ch], number_of_bits)
        st += convert_number_to_binary(int(num_lst[0], 2), number_of_bits)
        for i in range(len(num_lst) - 1):
            st += convert_number_to_binary(append_num, number_of_bits)
            st += convert_number_to_binary(int(num_lst[i + 1], 2), number_of_bits)
    num_whitespace[ch] = 0
    return st

def ispunctuation(ch):
    return ch in list(string.punctuation) + [chr(x) for x in range(0x2000, 0x2070)]
  
def bits_to_bytes(bitstring: str) -> bytes:
    return int(bitstring, 2).to_bytes(len(bitstring) // 8, "big")

def bytes_to_bits(b: bytes) -> str:
    return bin(int.from_bytes(b, "big"))[2:].zfill(len(b) * 8)