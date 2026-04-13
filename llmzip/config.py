number_of_bits = 19
unicode_size = 20
num_special_tokens = 17
token_threshold = 2 ** number_of_bits - num_special_tokens
p = 0.01
threshold = pow(2, number_of_bits) - num_special_tokens
lookback=3