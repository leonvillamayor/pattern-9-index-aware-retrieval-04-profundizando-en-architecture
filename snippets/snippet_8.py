class CircuitBreaker:
    def __init__(self, fail_threshold=5, cooloff_s=60):
        self.fail_threshold = fail_threshold
        self.cooloff_s = cooloff_s
        self.failures = 0
        self.opened_at = None

    def call(self, fn, *args):
        if self.opened_at and (time.time() - self.opened_at) < self.cooloff_s:
            return []  # vía caída, retornar vacío
        try:
            result = fn(*args)
            self.failures = 0
            return result
        except Exception:
            self.failures += 1
            if self.failures >= self.fail_threshold:
                self.opened_at = time.time()
            return []