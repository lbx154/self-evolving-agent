#!/usr/bin/env python3
"""Hard evaluation tasks that challenge even strong models.

Focus: multi-step algorithms, tricky edge cases, specific constraints.
These should bring gpt-5.4 baseline down to 50-70%.
"""

# Each tuple: (task_description, test_code)
# Test code is strict — common mistakes will fail.

HARD_EVAL_TASKS = [
    (
        "Write a Python function `lru_cache(capacity)` that returns a class implementing an LRU cache with `get(key)` and `put(key, value)` methods. `get` returns -1 if key not found. Both operations must be O(1).",
        """\
cache = lru_cache(2)
cache.put(1, 1)
cache.put(2, 2)
assert cache.get(1) == 1
cache.put(3, 3)  # evicts key 2
assert cache.get(2) == -1
cache.put(4, 4)  # evicts key 1
assert cache.get(1) == -1
assert cache.get(3) == 3
assert cache.get(4) == 4
print('PASS')
""",
    ),
    (
        "Write a Python function `serialize_tree(root)` and `deserialize_tree(data)` for a binary tree. Node class: `class TreeNode: def __init__(self, val=0, left=None, right=None)`. The serialized form should be a string. deserialize(serialize(tree)) must reconstruct the exact same tree, including None children.",
        """\
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val; self.left = left; self.right = right

root = TreeNode(1, TreeNode(2), TreeNode(3, TreeNode(4), TreeNode(5)))
data = serialize_tree(root)
assert isinstance(data, str)
root2 = deserialize_tree(data)
assert root2.val == 1
assert root2.left.val == 2
assert root2.right.val == 3
assert root2.right.left.val == 4
assert root2.right.right.val == 5
assert root2.left.left is None
assert root2.left.right is None
# Edge: empty tree
assert deserialize_tree(serialize_tree(None)) is None
print('PASS')
""",
    ),
    (
        "Write a Python function `min_window(s, t)` that finds the minimum window substring of s that contains all characters of t. Return '' if no such window exists. Must handle duplicate characters in t correctly.",
        """\
assert min_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_window("a", "a") == "a"
assert min_window("a", "aa") == ""
assert min_window("aa", "aa") == "aa"
assert min_window("bba", "ab") == "ba"
print('PASS')
""",
    ),
    (
        "Write a Python function `calculate(s)` that evaluates a basic math expression string with +, -, *, / (integer division, truncate toward zero), parentheses, and spaces. No eval() allowed.",
        """\
assert calculate("3+2*2") == 7
assert calculate(" 3/2 ") == 1
assert calculate(" 3+5 / 2 ") == 5
assert calculate("(1+(4+5+2)-3)+(6+8)") == 23
assert calculate("2*(5+5*2)/3+(6/2+8)") == 21
assert calculate("1-(-2)") == 3 or calculate("1-(-2)") == 3  # handle negative
print('PASS')
""",
    ),
    (
        "Write a Python function `word_break(s, wordDict)` that returns True if s can be segmented into space-separated words from wordDict. Use dynamic programming.",
        """\
assert word_break("leetcode", ["leet", "code"]) == True
assert word_break("applepenapple", ["apple", "pen"]) == True
assert word_break("catsandog", ["cats", "dog", "sand", "and", "cat"]) == False
assert word_break("", []) == True
assert word_break("aaaaaaa", ["aaa", "aaaa"]) == True
assert word_break("aaaaaab", ["aaa", "aaaa"]) == False
print('PASS')
""",
    ),
    (
        "Write a Python function `median_sorted_arrays(nums1, nums2)` that finds the median of two sorted arrays. Must run in O(log(min(m,n))) time.",
        """\
assert median_sorted_arrays([1, 3], [2]) == 2.0
assert median_sorted_arrays([1, 2], [3, 4]) == 2.5
assert median_sorted_arrays([], [1]) == 1.0
assert median_sorted_arrays([2], []) == 2.0
assert median_sorted_arrays([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) == 5.5
assert median_sorted_arrays([1], [2, 3, 4, 5, 6]) == 3.5
print('PASS')
""",
    ),
    (
        "Write a Python function `trap_rain(height)` that computes how much rainwater can be trapped given a list of bar heights.",
        """\
assert trap_rain([0,1,0,2,1,0,1,3,2,1,2,1]) == 6
assert trap_rain([4,2,0,3,2,5]) == 9
assert trap_rain([]) == 0
assert trap_rain([3]) == 0
assert trap_rain([3, 0, 3]) == 3
print('PASS')
""",
    ),
    (
        "Write a Python function `alien_order(words)` that returns the correct character order for an alien language given a sorted list of words. Return '' if invalid. If multiple valid orderings, return any one.",
        """\
r = alien_order(["wrt", "wrf", "er", "ett", "rftt"])
assert r.index('t') < r.index('f')
assert r.index('w') < r.index('e')
assert r.index('r') < r.index('t')
assert r.index('e') < r.index('r')
assert alien_order(["z", "x"]) != ""
assert alien_order(["z", "x", "z"]) == ""  # invalid
print('PASS')
""",
    ),
    (
        "Write a Python function `regex_match(s, p)` that implements regular expression matching with '.' (any single char) and '*' (zero or more of preceding element). Must match the entire string.",
        """\
assert regex_match("aa", "a") == False
assert regex_match("aa", "a*") == True
assert regex_match("ab", ".*") == True
assert regex_match("aab", "c*a*b") == True
assert regex_match("mississippi", "mis*is*p*.") == False
assert regex_match("", ".*") == True
assert regex_match("", "") == True
assert regex_match("a", "") == False
print('PASS')
""",
    ),
    (
        "Write a Python function `merge_intervals(intervals)` that merges all overlapping intervals. Each interval is [start, end]. Return sorted merged intervals.",
        """\
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[1,4],[0,4]]) == [[0,4]]
assert merge_intervals([]) == []
assert merge_intervals([[1,4],[2,3]]) == [[1,4]]
print('PASS')
""",
    ),
]

HARD_TRAIN_TASKS = [
    (
        "Write a Python function `longest_palindrome_substring(s)` that returns the longest palindromic substring.",
        """\
assert longest_palindrome_substring("babad") in ("bab", "aba")
assert longest_palindrome_substring("cbbd") == "bb"
assert longest_palindrome_substring("a") == "a"
assert longest_palindrome_substring("ac") in ("a", "c")
print('PASS')
""",
    ),
    (
        "Write a Python function `num_islands(grid)` that counts the number of islands in a 2D grid of '1's (land) and '0's (water).",
        """\
grid1 = [["1","1","1","1","0"],["1","1","0","1","0"],["1","1","0","0","0"],["0","0","0","0","0"]]
assert num_islands(grid1) == 1
grid2 = [["1","1","0","0","0"],["1","1","0","0","0"],["0","0","1","0","0"],["0","0","0","1","1"]]
assert num_islands(grid2) == 3
assert num_islands([]) == 0
print('PASS')
""",
    ),
    (
        "Write a Python function `top_k_frequent(nums, k)` that returns the k most frequent elements.",
        """\
assert sorted(top_k_frequent([1,1,1,2,2,3], 2)) == [1, 2]
assert top_k_frequent([1], 1) == [1]
assert sorted(top_k_frequent([4,4,4,1,1,2,2,2,3], 2)) == [2, 4]
print('PASS')
""",
    ),
    (
        "Write a Python function `max_profit_cooldown(prices)` that returns maximum profit with cooldown (after sell, must wait 1 day before buy).",
        """\
assert max_profit_cooldown([1,2,3,0,2]) == 3
assert max_profit_cooldown([1]) == 0
assert max_profit_cooldown([1, 2]) == 1
assert max_profit_cooldown([2, 1]) == 0
print('PASS')
""",
    ),
    (
        "Write a Python function `decode_string(s)` that decodes encoded strings like '3[a2[c]]' → 'accaccacc'.",
        """\
assert decode_string("3[a]2[bc]") == "aaabcbc"
assert decode_string("3[a2[c]]") == "accaccacc"
assert decode_string("2[abc]3[cd]ef") == "abcabccdcdcdef"
assert decode_string("abc3[cd]xyz") == "abccdcdcdxyz"
print('PASS')
""",
    ),
    (
        "Write a Python function `kth_smallest_bst(root, k)` for a BST. Node class: `class TreeNode: def __init__(self, val=0, left=None, right=None)`.",
        """\
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val; self.left = left; self.right = right
root = TreeNode(3, TreeNode(1, None, TreeNode(2)), TreeNode(4))
assert kth_smallest_bst(root, 1) == 1
assert kth_smallest_bst(root, 2) == 2
assert kth_smallest_bst(root, 3) == 3
assert kth_smallest_bst(root, 4) == 4
print('PASS')
""",
    ),
    (
        "Write a Python function `coin_change(coins, amount)` that returns the fewest number of coins needed to make up the amount. Return -1 if impossible.",
        """\
assert coin_change([1, 5, 10, 25], 30) == 2
assert coin_change([2], 3) == -1
assert coin_change([1], 0) == 0
assert coin_change([1, 2, 5], 11) == 3
assert coin_change([186, 419, 83, 408], 6249) == 20
print('PASS')
""",
    ),
    (
        "Write a Python function `partition_labels(s)` that partitions a string so each letter appears in at most one part. Return list of part sizes.",
        """\
assert partition_labels("ababcbacadefegdehijhklij") == [9, 7, 8]
assert partition_labels("eccbbbbdec") == [10]
assert partition_labels("abc") == [1, 1, 1]
print('PASS')
""",
    ),
]
