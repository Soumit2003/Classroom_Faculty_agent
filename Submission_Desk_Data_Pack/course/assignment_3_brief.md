# CS201 Data Structures — Assignment 3: Linked Lists and Stacks

**Course:** CS201 Data Structures, B.Tech CSE (2022 batch), Semester 5, Sections A and B
**Professor:** Prof. S. Mitra · **Teaching assistant:** Ritam Bose
**Released:** Friday 13 November 2026
**Deadline:** Friday 27 November 2026, 23:59 IST
**Total:** 100 marks

Answer all four questions. Code must be in Python 3. Use the `Node` class below for Question 2.

```python
class Node:
    def __init__(self, value, next=None):
        self.value = value
        self.next = next
```

## Question 1 (20 marks)
In no more than 200 words, compare arrays and singly linked lists on three points: inserting at the front, accessing an element by index, and memory use. Give one situation where you would choose each.

## Question 2 (30 marks)
Write a function `reverse_list(head)` that reverses a singly linked list **in place** and returns the new head. Include at least two test cases, one of them an empty list.

## Question 3 (30 marks)
Write a function `is_balanced(s)` that uses a **stack** to check whether the brackets `()`, `[]` and `{}` in a string are balanced. Include at least three test cases, at least one of them unbalanced.

## Question 4 (20 marks)
State the time and the space complexity of your `is_balanced` function, with a one-line justification for each. Then name one real-world use of a stack.

## How to submit
See `course_rules.md`. Marking follows `rubric.csv`.
