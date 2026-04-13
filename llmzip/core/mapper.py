from .utils import embed_multi_whitespace,convert_number_to_binary,is_all_same_chars,get_special_char,convert_binary_to_num

# Mapper
def map_function(st_lst, number_of_bits, num_special_tokens, unicode_size) -> str:
    assert number_of_bits < unicode_size

    mapped_st = '1'
    num_whitespace = {' ': 0, '\t': 0, '\n': 0}

    prev_special_space = False

    for idx2, lst in enumerate(st_lst):
        if idx2 % 2 == 1:
            mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9, 1)
            mapped_st += embed_multi_whitespace(num_whitespace, '\t', number_of_bits, 7, 9)
            mapped_st += embed_multi_whitespace(num_whitespace, '\n', number_of_bits, 8, 9)
            mapped_st += convert_number_to_binary(1, number_of_bits)    # Start of context window

        if len(lst) == 0:
            mapped_st += convert_number_to_binary(5, number_of_bits)

        for tok in lst:
            if type(tok) == type(1):
                if prev_special_space:
                    mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9)
                else:
                    mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9, 1)
                mapped_st += embed_multi_whitespace(num_whitespace, '\t', number_of_bits, 7, 9)
                mapped_st += embed_multi_whitespace(num_whitespace, '\n', number_of_bits, 8, 9)
                mapped_st += convert_number_to_binary(num_special_tokens + tok, number_of_bits)
                prev_special_space = False
            elif tok == ';':
                mapped_st += convert_number_to_binary(5, number_of_bits)
                prev_special_space = False
            elif is_all_same_chars(tok, ' '):
                num_whitespace[' '] += len(tok)
                if prev_special_space:
                    mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9)
                else:
                    mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9, 1)
                mapped_st += embed_multi_whitespace(num_whitespace, '\t', number_of_bits, 7, 9)
                mapped_st += embed_multi_whitespace(num_whitespace, '\n', number_of_bits, 8, 9)
                prev_special_space = False
            elif is_all_same_chars(tok, '\t'):
                if prev_special_space:
                    mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9)
                else:
                    mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9, 1)
                num_whitespace['\t'] += len(tok)
                mapped_st += embed_multi_whitespace(num_whitespace, '\t', number_of_bits, 7, 9)
                mapped_st += embed_multi_whitespace(num_whitespace, '\n', number_of_bits, 8, 9)
                prev_special_space = True
            elif is_all_same_chars(tok, '\n'):
                if prev_special_space:
                    mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9)
                else:
                    mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9, 1)
                mapped_st += embed_multi_whitespace(num_whitespace, '\t', number_of_bits, 7, 9)
                num_whitespace['\n'] += len(tok)
                mapped_st += embed_multi_whitespace(num_whitespace, '\n', number_of_bits, 8, 9)
                prev_special_space = True
            else:
                if prev_special_space:
                    mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9)
                else:
                    mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9, 1)
                mapped_st += embed_multi_whitespace(num_whitespace, '\t', number_of_bits, 7, 9)
                mapped_st += embed_multi_whitespace(num_whitespace, '\n', number_of_bits, 8, 9)
                mapped_st += convert_number_to_binary(3, number_of_bits)

                new_tok = tok[1:-1]
                for idx, ch in enumerate(new_tok):
                    next_token = convert_number_to_binary(ord(ch), unicode_size)
                    if next_token[:number_of_bits] == convert_number_to_binary(4, number_of_bits) or ord(ch) == get_special_char(unicode_size, number_of_bits):
                        mapped_st += get_special_char(unicode_size, number_of_bits)
                    mapped_st += convert_number_to_binary(ord(ch), unicode_size)
                mapped_st += convert_number_to_binary(4, number_of_bits)

                prev_special_space = False
            '''if mapped_st[-27:] == '000001000000001000000000110':
                tmp += 1'''

        if idx2 % 2 == 1:
            if prev_special_space:
                mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9)
            else:
                mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9, 1)
            mapped_st += embed_multi_whitespace(num_whitespace, '\t', number_of_bits, 7, 9)
            mapped_st += embed_multi_whitespace(num_whitespace, '\n', number_of_bits, 8, 9)
            mapped_st += convert_number_to_binary(2, number_of_bits)    # End of context window
    if prev_special_space:
        mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9)
    else:
        mapped_st += embed_multi_whitespace(num_whitespace, ' ', number_of_bits, 6, 9, 1)
    mapped_st += embed_multi_whitespace(num_whitespace, '\t', number_of_bits, 7, 9)
    mapped_st += embed_multi_whitespace(num_whitespace, '\n', number_of_bits, 8, 9)
    mapped_st += convert_number_to_binary(0, number_of_bits)    # End of document
    while len(mapped_st) % 8 != 0:
        mapped_st += '0'
    return mapped_st

# Demapper
def demap_function(output, number_of_bits, num_special_tokens, unicode_size) -> str:
    assert number_of_bits < unicode_size

    st_lst = []
    current_lst = []
    is_context = False
    i = 1

    prev_special_space = False

    while i + number_of_bits <= len(output):
        next_n_token = output[i : i + number_of_bits]
        if next_n_token == convert_number_to_binary(0, number_of_bits):
            if '1' not in output[i + number_of_bits:]:
                '''if is_context:
                    print(output[i + number_of_bits - 81 : i + number_of_bits])
                    raise EOFError('Unexpected EOD')'''
                if len(st_lst) == 0 or st_lst[-1] != current_lst:
                    st_lst.append(current_lst)
                return st_lst
            else:
                raise EOFError('Unexpected data after EOD')

            prev_special_space = False
        elif next_n_token == convert_number_to_binary(1, number_of_bits):
            if not is_context:
                if not prev_special_space and len(current_lst) == 0:
                    current_lst.append(' ')

                st_lst.append(current_lst)
                current_lst = []
                is_context = True
            else:
                raise ValueError('Nested context window')

            prev_special_space = False
        elif next_n_token == convert_number_to_binary(2, number_of_bits):
            if is_context:
                st_lst.append(current_lst)
                current_lst = []
                is_context = False
            else:
                raise ValueError('Missing beginning of context window')

            prev_special_space = False
        elif next_n_token == convert_number_to_binary(3, number_of_bits):
            if not is_context:
                raise ValueError('Unexpected token outside context window')

            if not prev_special_space and len(current_lst) != 0 and (type(current_lst[-1]) == type(1) or not is_all_same_chars(current_lst[-1], ' ') and current_lst != ';'):
                current_lst.append(' ')

            i += number_of_bits
            word = '<'

            while True:
                if i + number_of_bits > len(output):
                    raise EOFError('Unexpected EOD')

                next_n_token = output[i : i + number_of_bits]
                if next_n_token == convert_number_to_binary(4, number_of_bits):
                    word += '>'
                    current_lst.append(word)

                    break
                else:
                    if i + unicode_size > len(output):
                        raise EOFError('Unexpected EOD')

                    next_char_token = output[i : i + unicode_size]
                    if next_char_token == get_special_char(unicode_size, number_of_bits):
                        i += unicode_size
                        if i + unicode_size > len(output):
                            raise EOFError('Unexpected EOD')

                        next_char_token = output[i : i + unicode_size]
                        word += chr(convert_binary_to_num(next_char_token))
                    else:
                        word += chr(convert_binary_to_num(next_char_token))

                    i += unicode_size

            prev_special_space = False
        elif next_n_token == convert_number_to_binary(4, number_of_bits):
            raise ValueError('Missing beginning of rare token')
        elif next_n_token == convert_number_to_binary(5, number_of_bits):
            current_lst.append(';')

            prev_special_space = True
        elif next_n_token == convert_number_to_binary(6, number_of_bits):
            i += number_of_bits

            if i + number_of_bits > len(output):
                raise EOFError('Unexpected EOD')

            next_n_token = output[i : i + number_of_bits]
            num_occurences = convert_binary_to_num(next_n_token)
            i += number_of_bits

            if i + number_of_bits > len(output):
                raise EOFError('Unexpected EOD')

            next_n_token = output[i : i + number_of_bits]
            while next_n_token == convert_number_to_binary(9, number_of_bits):
                i += number_of_bits

                if i + number_of_bits > len(output):
                    raise EOFError('Unexpected EOD')

                next_n_token = output[i : i + number_of_bits]
                num_occurences = (num_occurences << number_of_bits) + convert_binary_to_num(next_n_token)
                i += number_of_bits

                if i + number_of_bits > len(output):
                    raise EOFError('Unexpected EOD')

                next_n_token = output[i : i + number_of_bits]

            if num_occurences == 0:
                raise ValueError('Invalid occurrences of spaces')

            current_lst.append(' ' * num_occurences)
            i -= number_of_bits

            prev_special_space = False
        elif next_n_token == convert_number_to_binary(7, number_of_bits):
            i += number_of_bits

            if i + number_of_bits > len(output):
                raise EOFError('Unexpected EOD')

            next_n_token = output[i : i + number_of_bits]
            num_occurences = convert_binary_to_num(next_n_token)
            i += number_of_bits

            if i + number_of_bits > len(output):
                raise EOFError('Unexpected EOD')

            next_n_token = output[i : i + number_of_bits]
            while next_n_token == convert_number_to_binary(9, number_of_bits):
                i += number_of_bits

                if i + number_of_bits > len(output):
                    raise EOFError('Unexpected EOD')

                next_n_token = output[i : i + number_of_bits]
                num_occurences = (num_occurences << number_of_bits) + convert_binary_to_num(next_n_token)
                i += number_of_bits

                if i + number_of_bits > len(output):
                    raise EOFError('Unexpected EOD')

                next_n_token = output[i : i + number_of_bits]

            if num_occurences == 0:
                raise ValueError('Invalid occurrences of tabs')

            current_lst.append('\t' * num_occurences)
            i -= number_of_bits

            prev_special_space = True
        elif next_n_token == convert_number_to_binary(8, number_of_bits):
            i += number_of_bits

            if i + number_of_bits > len(output):
                raise EOFError('Unexpected EOD')

            next_n_token = output[i : i + number_of_bits]
            num_occurences = convert_binary_to_num(next_n_token)
            i += number_of_bits

            if i + number_of_bits > len(output):
                raise EOFError('Unexpected EOD')

            next_n_token = output[i : i + number_of_bits]
            while next_n_token == convert_number_to_binary(9, number_of_bits):
                i += number_of_bits

                if i + number_of_bits > len(output):
                    raise EOFError('Unexpected EOD')

                next_n_token = output[i : i + number_of_bits]
                num_occurences = (num_occurences << number_of_bits) + convert_binary_to_num(next_n_token)
                i += number_of_bits

                if i + number_of_bits > len(output):
                    raise EOFError('Unexpected EOD')

                next_n_token = output[i : i + number_of_bits]

            if num_occurences == 0:
                raise ValueError('Invalid occurrences of newlines')

            current_lst.append('\n' * num_occurences)
            i -= number_of_bits

            prev_special_space = True
        elif next_n_token == convert_number_to_binary(9, number_of_bits):
            raise ValueError('Missing whitespace mark')
        elif convert_binary_to_num(next_n_token) in range(num_special_tokens):
            raise ValueError('Encountered reserved token')
        else:
            if not is_context:
                raise ValueError('Unexpected token outside context window')

            if not prev_special_space and len(current_lst) != 0 and (type(current_lst[-1]) == type(1) or not is_all_same_chars(current_lst[-1], ' ') and current_lst[-1] != ';'):
                current_lst.append(' ')

            current_lst.append(convert_binary_to_num(next_n_token) - num_special_tokens)

            prev_special_space = False

        i += number_of_bits

    raise EOFError('Missing EOD')