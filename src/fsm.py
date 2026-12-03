"""Finite-state-machine primitives used to constrain generated tokens."""


class State:
    """Named state in a finite-state grammar."""

    def __init__(self, name: str) -> None:
        """Initialize a state with a unique descriptive name."""
        self._name = name

    @property
    def name(self) -> str:
        """Return the state's name."""
        return self._name

    def __eq__(self, value: object) -> bool:
        """Compare states by name."""
        if isinstance(value, State):
            return self.name == value.name
        return False

    def __hash__(self) -> int:
        """Return a hash derived from the state name."""
        return hash(self.name)


class TransitionTable:
    """Map source states and tokens to destination states."""

    def __init__(self) -> None:
        """Initialize an empty transition table."""
        self._table: dict[
            tuple[State, State],
            set[int]
        ] = {}

    def get_allowed_token(
            self,
            state: State,
            ) -> set[int]:
        """Return all tokens that may be consumed from ``state``."""
        result = set[int]()
        for src, dst in self._table:
            val = self._table[(src, dst)]
            if src == state:
                result = result.union(val)
        return result

    def get_dst(self, state: State, token: int) -> State | None:
        """Return the destination reached from ``state`` with ``token``."""
        for src, dst in self._table:
            if src == state and token in self._table[(src, dst)]:
                return dst
        return None

    def add_transition(
            self,
            src: State,
            dst: State,
            token: set[int]
            ) -> None:
        """Add one or more token transitions between two states."""
        temp = self._table.get((src, dst), set())
        self._table[(src, dst)] = temp.union(token)


class Grammar:
    """Track state, consumed tokens, and token limits while parsing output."""

    def __init__(
            self,
            transition_table: TransitionTable,
            initial_state: State,
            final_state: State,
            max_tokens: int = 128
            ) -> None:
        """Initialize a grammar with a transition table and token limit."""
        if max_tokens < 1:
            raise ValueError("max_tokens must be greater than zero")
        self._table = transition_table
        self._state = initial_state
        self._final_state = final_state
        self._result = list[int]()
        self._max_tokens = max_tokens
        self._token_count = 0

    @property
    def result(self) -> list[int]:
        """Return the consumed token IDs in generation order."""
        return self._result

    @property
    def state(self) -> State:
        """Return the current state."""
        return self._state

    @property
    def token(self) -> set[int]:
        """Return the token IDs allowed in the current state."""
        return self._table.get_allowed_token(self.state)

    @property
    def has_ended(self) -> bool:
        """Return whether the grammar has reached its final state."""
        return self.state == self._final_state

    @property
    def max_tokens(self) -> int:
        """Return the maximum number of tokens that may be consumed."""
        return self._max_tokens

    @property
    def limit_reached(self) -> bool:
        """Return whether the grammar's token limit has been reached."""
        return self._token_count >= self._max_tokens

    def consume(self, token: int) -> bool:
        """Consume a token if it is allowed and the limit permits it."""
        if self.limit_reached:
            return False
        self._token_count += 1
        if token in self._table.get_allowed_token(self._state):
            state = self._table.get_dst(self.state, token)
            self._state = state if state else self._final_state
            self._result.append(token)
            return True
        return False
