# Arjun Mehta  CSE/22/005
# CS201 Assignment 3 - Q2 and Q3 (Q1 and Q4 handwritten, uploaded as image)

class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next


# ---------- Q2 ----------
def reverse_list(head):
    prev = None
    curr = head
    while curr:
        nxt = curr.next      # save the rest of the list
        curr.next = prev     # turn the pointer around
        prev = curr
        curr = nxt
    return prev

def from_list(values):
    head = None
    for v in reversed(values):
        head = Node(v, head)
    return head

def to_list(head):
    out = []
    while head:
        out.append(head.value)
        head = head.next
    return out


if __name__ == "__main__":
    assert to_list(reverse_list(from_list([1, 2, 3, 4, 5]))) == [5, 4, 3, 2, 1]
    assert to_list(reverse_list(from_list([]))) == []
    assert to_list(reverse_list(from_list([1]))) == [1]


# ---------- Q3 ----------
def is_balanced(s):
    want = {')': '(', ']': '[', '}': '{'}
    stack = []
    for ch in s:
        if ch in '([{':
            stack.append(ch)
        elif ch in want:
            if not stack or stack.pop() != want[ch]:
                return False
    return len(stack) == 0


if __name__ == "__main__":
    assert is_balanced("([]{})")
    assert not is_balanced("([)]")
    assert not is_balanced("(((")
    print("all tests ok")
