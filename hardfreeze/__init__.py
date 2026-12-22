"""
hardfreeze – task-incremental continual learning by structured hard freezing.

One full-width backbone is shared by every task. Each hidden unit (conv filter or FC neuron) has an owner: FREE, or
the task that consolidated it. Task t trains its free units on top of the frozen units of tasks < t, a scorer ranks
the free units, the best are given to task t and frozen, and the rest are released for the next task. At inference
the task id selects the units with owner <= t and head t. See docs/design.md.
"""

__version__ = "0.1.0"
