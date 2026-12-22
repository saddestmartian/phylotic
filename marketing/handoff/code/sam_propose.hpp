        int32_t v = states_[last_].link;
        while (v > 0 && states_[v].len >= min_match) {
            int32_t ep = states_[v].latest_pos;
            if (ep >= n_tok - 1) ep = states_[v].prev_pos;
            if (ep >= 0 && ep + 1 < n_tok) {
                const int avail = std::min(max_k, n_tok - 1 - ep);
                for (int k = 0; k < avail; ++k) {
                    out_buf[k] = tokens_[ep + 1 + k];
                }
                if (out_info) {
                    out_info->match_len = states_[v].len;
                    out_info->match_end_pos = ep;
                    out_info->n_proposed = avail;
                }
                return avail;
            }
            v = states_[v].link;
        }
