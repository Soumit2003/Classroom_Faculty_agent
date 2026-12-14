# Kunal Ghosh, roll 18, section B
# CS201 assignment 3

# ---------- Question 1 ----------
"""
Array: getting element by index is O(1). Adding at front is O(n) because shifting.
Linked list: adding at front is O(1). Getting by index is O(n).
Memory: linked list uses extra memory for pointers.
Use linked list for a playlist, array for storing marks.
"""

# ---------- Question 2 ----------
class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next

def reverse_list(head):
    prev = None
    while head:
        nxt = head.next
        head.next = prev
        prev = head
        head = nxt
    return prev

h = Node(1, Node(2, Node(3)))
r = reverse_list(h)
print(r.value)  # 3

# ---------- Question 3 ----------
def is_balanced(s):
    round_ = square = curly = 0
    for ch in s:
        if ch == "(": round_ += 1
        elif ch == ")": round_ -= 1
        elif ch == "[": square += 1
        elif ch == "]": square -= 1
        elif ch == "{": curly += 1
        elif ch == "}": curly -= 1
        if round_ < 0 or square < 0 or curly < 0:
            return False
    return round_ == 0 and square == 0 and curly == 0

print(is_balanced("([]){}"))  # True
print(is_balanced("(()"))     # False
print(is_balanced("{[]}"))    # True

# ---------- Question 4 ----------
"""
Time is O(n) because we go through the string once.
Space is O(1) because only three counters are used, no extra list.
Stack is used for undo in MS Word.
"""
