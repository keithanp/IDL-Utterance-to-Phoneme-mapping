import numpy as np

class GreedySearchDecoder(object):

    def __init__(self, symbol_set):
        """
        
        Initialize instance variables

        Argument(s)
        -----------

        symbol_set [list[str]]:
            all the symbols (the vocabulary without blank)

        """

        self.symbol_set = symbol_set


    def decode(self, y_probs):
        """

        Perform greedy search decoding

        Input
        -----

        y_probs [np.array, dim=(len(symbols) + 1, seq_length, batch_size)]
            batch size for part 1 will remain 1, but if you plan to use your
            implementation for part 2 you need to incorporate batch_size

        Returns
        -------

        decoded_path [str]:
            compressed symbol sequence i.e. without blanks or repeated symbols

        path_prob [float]:
            forward probability of the greedy path

        """

        decoded_path = []
        blank = 0
        path_prob = 1

        # TODO: Implement the greedy search decoding algorithm here

        seq_len = y_probs.shape[1]
        batch_idx = 0
        prev_symbol = None
        for t in range(seq_len):
            curr_idx = np.argmax(y_probs[:, t, batch_idx])
            path_prob *= y_probs[curr_idx, t, batch_idx]
            if curr_idx != blank and curr_idx != prev_symbol:
                decoded_path.append(self.symbol_set[curr_idx - 1])
            prev_symbol = curr_idx
        decoded_path = "".join(decoded_path)

        return decoded_path, path_prob
        #raise NotImplementedError


class BeamSearchDecoder(object):

    def __init__(self, symbol_set, beam_width):
        """

        Initialize instance variables

        Argument(s)
        -----------

        symbol_set [list[str]]:
            all the symbols (the vocabulary without blank)

        beam_width [int]:
            beam width for selecting top-k hypotheses for expansion

        """

        self.symbol_set = symbol_set
        self.beam_width = beam_width

    def decode(self, y_probs):
        """
        
        Perform beam search decoding

        Input
        -----

        y_probs [np.array, dim=(len(symbols) + 1, seq_length, batch_size)]
			batch size for part 1 will remain 1, but if you plan to use your
			implementation for part 2 you need to incorporate batch_size

        Returns
        -------
        
        best_path [str]:
            the symbol sequence with the best path score (forward probability)

        merged_paths [dict]:
            all the final merged paths with their scores

        """
        T = y_probs.shape[1]
        batch_idx = 0
        blank = 0

        # t = 0 initialization
        paths_blank = {"": y_probs[blank, 0, batch_idx]}
        paths_symbol = {}

        for s in range(1, len(self.symbol_set) + 1):
            symbol = self.symbol_set[s - 1]
            paths_symbol[symbol] = y_probs[s, 0, batch_idx]

        for t in range(1, T):
            # prune: treat blank-ending and symbol-ending as separate beam entries
            all_entries = []
            for path, score in paths_blank.items():
                all_entries.append((path, 'b', score))
            for path, score in paths_symbol.items():
                all_entries.append((path, 's', score))
            all_entries.sort(key=lambda x: x[2], reverse=True)
            top_entries = all_entries[:self.beam_width]

            pruned_blank = {}
            pruned_symbol = {}
            for path, etype, score in top_entries:
                if etype == 'b':
                    pruned_blank[path] = score
                else:
                    pruned_symbol[path] = score

            keep = set()
            for path, _, _ in top_entries:
                keep.add(path)

            new_blank = {}
            new_symbol = {}

            for path in keep:
                pb = pruned_blank.get(path, 0.0)
                ps = pruned_symbol.get(path, 0.0)

                # extend with blank
                new_blank[path] = new_blank.get(path, 0.0) + (pb + ps) * y_probs[blank, t, batch_idx]

                # extend with symbols
                for s in range(1, len(self.symbol_set) + 1):
                    symbol = self.symbol_set[s - 1]
                    prob = y_probs[s, t, batch_idx]

                    if len(path) > 0 and path[-1] == symbol:
                        # same symbol as last character
                        # from symbol-ending: stays same collapsed path
                        new_symbol[path] = new_symbol.get(path, 0.0) + ps * prob
                        # from blank-ending: append repeated symbol
                        new_path = path + symbol
                        new_symbol[new_path] = new_symbol.get(new_path, 0.0) + pb * prob
                    else:
                        new_path = path + symbol
                        new_symbol[new_path] = new_symbol.get(new_path, 0.0) + (pb + ps) * prob

            paths_blank = new_blank
            paths_symbol = new_symbol

        # final merge
        merged_paths = {}
        for path in set(paths_blank.keys()) | set(paths_symbol.keys()):
            merged_paths[path] = paths_blank.get(path, 0.0) + paths_symbol.get(path, 0.0)

        best_path = max(merged_paths, key=merged_paths.get)

        return best_path, merged_paths