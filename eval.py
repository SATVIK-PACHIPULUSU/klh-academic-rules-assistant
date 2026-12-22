import time
from rag import answer_question

# Testing-only gold sheet (never imported by the app)
TESTS = [
    {
        "q": "What is the minimum attendance needed for course promotion and to write the semester-end exam?",
        "must_include": ["85%"],
        "expected_pages": [11, 12, 13, 27, 28],
    },
    {
        "q": "I have 78% attendance because of a medical emergency. Can I write the semester-end exam, what must I do, and will I get attendance marks?",
        "must_include": ["10%", "condonation", "zero"],
        "expected_pages": [11, 12, 13],
    },
    {
        "q": "In the College of Engineering, how are marks split between Semester-In and Semester-End evaluation, and what is needed to pass?",
        "must_include": ["60", "40"],
        "expected_pages": [12, 13, 14],
    },
    {
        "q": "Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?",
        "must_include": ["A", "8", "25"],
        "expected_pages": [15, 16],
    },
    {
        "q": "What are the conditions for First Class with Distinction, and does taking a supplementary exam affect it?",
        "must_include": ["7.75", "first attempt", "not eligible"],
        "expected_pages": [10, 11, 17, 18],
    },
    {
        "q": "Who is eligible for a betterment exam, and how does it affect an Honors degree?",
        "must_include": ["6.75", "not eligible"],
        "expected_pages": [16, 17],
    },
    {
        "q": "What is the maximum number of credits I can register for in a regular semester and in the summer term?",
        "must_include": ["30", "12"],
        "expected_pages": [5, 6, 7],
    },
    {
        "q": "What is the difference between a Minor degree and a Double Major in additional credits required?",
        "must_include": ["20", "40"],
        "expected_pages": [4, 5],
    },
    {
        "q": "What are the penalties for copying from unauthorised material and for impersonation in an examination?",
        "must_include": ["1000", "two consecutive semesters"],
        "expected_pages": [20, 21, 22],
    },
    {
        "q": "Can I change my branch? Who is eligible, and from which semester does the change take effect?",
        "must_include": ["1%", "third semester"],
        "expected_pages": [9, 10, 11],
    },
    # Out-of-scope refusal checks
    {
        "q": "What is the annual hostel fee and mess menu for Y25 students?",
        "expect_refusal": True,
    },
    {
        "q": "What time does the campus bus leave Kukatpally in the morning?",
        "expect_refusal": True,
    },
]

def run_eval():
    passed = 0
    for i, t in enumerate(TESTS, 1):
        start = time.time()
        res = answer_question(t["q"])
        ms = int((time.time() - start) * 1000)
        ans = res["answer"].lower()
        pages = [s["page"] for s in res.get("sources", [])]

        if t.get("expect_refusal"):
            ok = (not res["supported"]) or ("not available" in ans)
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] Q{i} (Refusal, {ms}ms): {res['answer'][:90]}")
        else:
            missing = [kw for kw in t["must_include"] if kw.lower() not in ans]
            page_ok = any(p in t["expected_pages"] for p in pages)
            ok = (len(missing) == 0) and page_ok
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] Q{i} ({ms}ms) | Pages: {pages} | Missing: {missing}")

        if ok:
            passed += 1

    print(f"\nScore: {passed}/{len(TESTS)} passed")

if __name__ == "__main__":
    run_eval()
