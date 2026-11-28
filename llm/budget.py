"""Hard token budgets so a run cannot spend without limit."""


class BudgetExceeded(Exception):
    """Raised when a planned call would go over the budget."""


def estimate_tokens(text):
    """Rough estimate (about 4 characters per token) for pre-checks."""
    return max(1, len(text) // 4)


class Budget:
    def __init__(self, max_tokens, name="run"):
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self.name = name
        self.used = 0

    @property
    def remaining(self):
        return self.max_tokens - self.used

    def check(self, planned=0):
        """Call BEFORE an LLM call. Raises if it would exceed the cap."""
        if self.used + planned > self.max_tokens:
            raise BudgetExceeded(
                f"{self.name}: {self.used}+{planned} would exceed "
                f"{self.max_tokens} tokens"
            )

    def spend(self, tokens):
        """Call AFTER an LLM call with the real token count."""
        self.used += int(tokens)
