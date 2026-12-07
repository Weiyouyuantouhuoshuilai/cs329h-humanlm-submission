"""Token-level oracle shared by V1 evaluation and CPU correctness checks."""
def banned_next_tokens(tokens,n):
    if n<=0:return set()
    if len(tokens)+1<n:return set()
    prefix=tuple(tokens[-(n-1):]) if n>1 else ()
    return {tokens[i+n-1] for i in range(len(tokens)-n+1) if tuple(tokens[i:i+n-1])==prefix}
