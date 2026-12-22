    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int accepted = 0;
    for (int i = 0; i < T - 1; ++i) {
        int32_t pred = target_argmax[i];
        out_tokens[accepted++] = pred;
        if (pred != draft_tokens[i + 1]) {
            *out_n_accept = accepted;
            return;
        }
    }
    // All T-1 draft tokens accepted -> emit T-th bonus token from position T-1!
    out_tokens[accepted++] = target_argmax[T - 1];
    *out_n_accept = accepted;
}
