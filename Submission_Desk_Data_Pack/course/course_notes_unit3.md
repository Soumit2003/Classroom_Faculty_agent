# CS201 Course Notes — Unit 3: Linked Lists and Stacks

## 3.1 Arrays
An array stores elements next to each other in memory. Because of this, the element at index i can be found directly: access by index is O(1).
Inserting at the front means shifting every existing element one place to the right, which is O(n).
Arrays use memory efficiently per element (no extra pointers). A Python list is a dynamic array: it keeps spare capacity and grows by allocating a larger block and copying, so appending at the end is amortised O(1).

## 3.2 Singly linked lists
A singly linked list is a chain of nodes. Each node holds a value and a reference (`next`) to the following node. The list is reached through its first node, the head.
- Inserting at the front is O(1): create a node whose `next` is the old head and make it the new head.
- Accessing the element at index i is O(n): you must walk from the head, one node at a time.
- Each node stores an extra reference, so a linked list uses more memory per element than an array.
Linked lists suit data that grows and shrinks often at the front, such as a queue of tasks being added and removed; arrays suit data read often by position, such as a table of marks looked up by roll number.

## 3.3 Reversing a linked list (idea only)
To reverse a list in place, walk through it once and turn each `next` reference around so it points to the previous node. You need to remember the previous node and save the next node before you change the current node's reference. When the walk ends, the previous node is the new head. Think about what should happen for an empty list and for a single node.

## 3.4 Stacks
A stack is a last-in, first-out (LIFO) collection: the last item pushed is the first popped.
In Python, a list works as a stack: `append` pushes and `pop` removes the last item. Both are amortised O(1).
Uses of stacks include undo in editors, the back button in browsers, the call stack that tracks function calls, and evaluating expressions.

## 3.5 Complexity reminders
Time complexity counts how the number of steps grows with the input size n. Space complexity counts the extra memory used, not the input itself.
A single pass over a string of length n is O(n) time. A stack that may hold up to n items needs O(n) space in the worst case.
