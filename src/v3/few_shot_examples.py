"""
Dynamic Few-Shot Example Selection for V3 Generator

Returns type-specific few-shot examples to inject into the generation prompt.
Query type classification is done by the decomposer (zero added latency).
"""


# ---------------------------------------------------------------------------
# Type-specific extraction hints (appended to user message)
# ---------------------------------------------------------------------------

TYPE_HINTS: dict[str, str] = {
    "comparison": "List EVERY advantage and EVERY disadvantage. Do NOT summarize — enumerate each.",
    "process": "Extract EVERY specific step, law name, agency, protection, and exception.",
    "numerical": "Extract EVERY percentage, dollar amount, threshold, and comparison figure.",
    "synthesis": "Cover EACH aspect thoroughly using ALL relevant documents.",
    "definition": "Define clearly, then provide ALL practical guidance, exceptions, and caveats.",
    "eligibility": "Extract EVERY requirement, threshold, minimum score, alternative path, and exception. List what qualifies AND what disqualifies.",
}


# ---------------------------------------------------------------------------
# Few-shot examples by bucket (4-5 per bucket)
# ---------------------------------------------------------------------------

EXAMPLES: dict[str, list[dict]] = {
    # ===== COMPARISON =====
    "comparison": [
        {
            "query": "What are the pros and cons of a 15-year vs 30-year mortgage?",
            "documents": (
                '[0] Title: Choosing Between 15-Year and 30-Year Mortgages\n'
                'A 15-year mortgage typically carries a lower interest rate — often 0.5% to 1% less than a 30-year. '
                'Monthly payments are significantly higher, but you pay far less total interest. For example, on a '
                '$300,000 loan at 6.5% (30-year) vs 6% (15-year), the 30-year costs about $382,000 in total interest '
                'while the 15-year costs roughly $155,000. The 30-year gives more cash flow flexibility — the lower '
                'payment frees money for emergencies, investing, or other debt. However, you build equity much slower. '
                'With a 15-year, you own your home outright sooner and pay less overall, but the higher payment means '
                'less room in your budget and you may qualify for a smaller loan amount.'
            ),
            "response": (
                '{"answer": "Here are the key trade-offs between a **15-year** and **30-year** mortgage [0]:\\n\\n'
                '**15-Year Pros:**\\n'
                '- **Lower interest rate** — typically **0.5% to 1% less** than a 30-year [0]\\n'
                '- **Far less total interest** — roughly **$155,000** vs **$382,000** on a $300K loan [0]\\n'
                '- **Build equity faster** and own your home outright sooner [0]\\n\\n'
                '**15-Year Cons:**\\n'
                '- **Significantly higher monthly payments** [0]\\n'
                '- **Less budget flexibility** — tighter cash flow [0]\\n'
                '- **May qualify for a smaller loan** amount [0]\\n\\n'
                '**30-Year Pros:**\\n'
                '- **Lower monthly payments** — frees cash for emergencies, investing, or other debt [0]\\n'
                '- **More cash flow flexibility** [0]\\n\\n'
                '**30-Year Cons:**\\n'
                '- **Much more total interest** over the life of the loan [0]\\n'
                '- **Build equity much slower** [0]",'
                '"claims": ['
                '{"claim": "15-year rate typically 0.5-1% less than 30-year", "fact_index": 0},'
                '{"claim": "30-year costs ~$382K interest vs ~$155K for 15-year on $300K loan", "fact_index": 0},'
                '{"claim": "30-year frees cash for emergencies, investing, or other debt", "fact_index": 0},'
                '{"claim": "15-year builds equity faster", "fact_index": 0},'
                '{"claim": "Higher 15-year payments may mean qualifying for smaller loan", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "Is it worth it to pay for credit monitoring?",
            "documents": (
                '[0] Title: Credit Monitoring vs Identity Monitoring\n'
                'Credit monitoring services track changes to your credit report and alert you to new accounts, '
                'inquiries, or delinquencies. Many are free — Chase Credit Journey, Credit Karma, and most major '
                'banks offer no-cost credit monitoring. Paid services ($10-$30/month) often bundle identity monitoring, '
                'which watches the dark web, public records, and financial accounts for signs of fraud. They may also '
                'include identity theft insurance ($25,000 to $1 million) and dedicated recovery specialists. Free '
                'services are usually sufficient for basic credit monitoring. Paid plans make more sense if you\'ve '
                'already been a victim of identity theft or want comprehensive protection.'
            ),
            "response": (
                '{"answer": "Whether paid credit monitoring is worth it depends on your situation [0]:\\n\\n'
                '**Free credit monitoring** (available from Chase Credit Journey, Credit Karma, and most major banks) [0]:\\n'
                '- Tracks changes to your credit report [0]\\n'
                '- Alerts you to **new accounts, inquiries, or delinquencies** [0]\\n'
                '- **Usually sufficient** for basic credit monitoring [0]\\n\\n'
                '**Paid services ($10-$30/month)** bundle additional features [0]:\\n'
                '- **Identity monitoring** — watches the dark web, public records, and financial accounts for fraud [0]\\n'
                '- **Identity theft insurance** ($25,000 to $1 million coverage) [0]\\n'
                '- **Dedicated recovery specialists** [0]\\n\\n'
                'Paid plans make more sense if you\'ve **already been a victim of identity theft** or want comprehensive protection [0]. '
                'Otherwise, free services cover the basics.",'
                '"claims": ['
                '{"claim": "Chase Credit Journey, Credit Karma, and most banks offer free monitoring", "fact_index": 0},'
                '{"claim": "Paid services cost $10-$30/month", "fact_index": 0},'
                '{"claim": "Paid plans include dark web, public records, and financial account monitoring", "fact_index": 0},'
                '{"claim": "Identity theft insurance ranges $25K to $1M", "fact_index": 0},'
                '{"claim": "Free is usually sufficient for basic monitoring", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "What's the difference between APY and interest rate?",
            "documents": (
                '[0] Title: APY vs Interest Rate\n'
                'The interest rate (also called the nominal rate) is the base percentage a bank pays on your deposit '
                'or charges on a loan. APY (Annual Percentage Yield) includes the effect of compound interest — how '
                'often interest is added to your balance. An account with a 5% interest rate compounded monthly has '
                'an APY of about 5.12%. The more frequently interest compounds, the higher the APY relative to the '
                'nominal rate. For savings accounts, APY gives a more accurate picture of your actual earnings. For '
                'loans, the equivalent concept is APR (Annual Percentage Rate), which includes fees and costs. When '
                'comparing savings accounts, always compare APY, not nominal rates, since compounding frequency varies.'
            ),
            "response": (
                '{"answer": "The **interest rate** (nominal rate) is the base percentage a bank pays or charges, '
                'while **APY (Annual Percentage Yield)** includes the effect of **compound interest** [0].\\n\\n'
                '**Key differences:**\\n'
                '- APY accounts for **how often interest compounds** — monthly, daily, etc. [0]\\n'
                '- Example: a **5% nominal rate** compounded monthly = **~5.12% APY** [0]\\n'
                '- The **more frequently** interest compounds, the **higher the APY** relative to the nominal rate [0]\\n'
                '- For **savings accounts**, APY gives a more accurate picture of actual earnings [0]\\n'
                '- For **loans**, the equivalent is **APR** (Annual Percentage Rate), which includes fees and costs [0]\\n\\n'
                'When comparing savings accounts, always compare **APY, not nominal rates**, since compounding frequency varies between banks [0].",'
                '"claims": ['
                '{"claim": "Interest rate is the base percentage; APY includes compound interest", "fact_index": 0},'
                '{"claim": "5% nominal rate compounded monthly equals ~5.12% APY", "fact_index": 0},'
                '{"claim": "More frequent compounding means higher APY", "fact_index": 0},'
                '{"claim": "APR is the loan equivalent including fees", "fact_index": 0},'
                '{"claim": "Compare APY not nominal rates for savings accounts", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "Should I buy a certified pre-owned or regular used car?",
            "documents": (
                '[0] Title: Certified Pre-Owned vs Regular Used Cars\n'
                'Certified pre-owned (CPO) vehicles go through a manufacturer inspection (often 100-200 points) '
                'and come with an extended warranty — typically 1-2 years beyond the original factory warranty. They '
                'also often include perks like roadside assistance and special financing rates. However, CPO cars '
                'cost $1,000 to $3,000 more than comparable non-certified used cars. Regular used cars offer more '
                'negotiating room on price and a wider selection, but you take on more risk since there\'s no '
                'manufacturer backing. You can mitigate this with a pre-purchase inspection ($100-$200) and an '
                'aftermarket warranty, though aftermarket warranties vary widely in coverage.'
            ),
            "response": (
                '{"answer": "Both options have distinct advantages [0]:\\n\\n'
                '**Certified Pre-Owned (CPO) Pros:**\\n'
                '- **Manufacturer inspection** — often **100-200 point** check [0]\\n'
                '- **Extended warranty** — typically **1-2 years** beyond factory warranty [0]\\n'
                '- Perks like **roadside assistance** and **special financing rates** [0]\\n'
                '- **Manufacturer backing** reduces risk [0]\\n\\n'
                '**CPO Cons:**\\n'
                '- Costs **$1,000 to $3,000 more** than comparable non-certified used cars [0]\\n\\n'
                '**Regular Used Car Pros:**\\n'
                '- **More negotiating room** on price [0]\\n'
                '- **Wider selection** of vehicles [0]\\n\\n'
                '**Regular Used Car Cons:**\\n'
                '- **More risk** — no manufacturer backing [0]\\n'
                '- Can mitigate with a **pre-purchase inspection ($100-$200)** and aftermarket warranty, '
                'though aftermarket warranties **vary widely in coverage** [0]",'
                '"claims": ['
                '{"claim": "CPO vehicles go through 100-200 point manufacturer inspection", "fact_index": 0},'
                '{"claim": "CPO warranty extends 1-2 years beyond factory", "fact_index": 0},'
                '{"claim": "CPO costs $1,000-$3,000 more than comparable used", "fact_index": 0},'
                '{"claim": "Regular used cars offer more negotiating room and wider selection", "fact_index": 0},'
                '{"claim": "Pre-purchase inspection costs $100-$200", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
    ],

    # ===== PROCESS =====
    "process": [
        {
            "query": "How do I dispute an error on my credit report?",
            "documents": (
                '[0] Title: Disputing Credit Report Errors Under the FCRA\n'
                'Under the Fair Credit Reporting Act (FCRA), you have the right to dispute inaccurate information '
                'on your credit report. Step 1: Get your free annual report from AnnualCreditReport.com from all '
                'three bureaus — Experian, Equifax, and TransUnion. Step 2: Identify the error and gather supporting '
                'documents (receipts, statements, correspondence). Step 3: File a dispute directly with the credit '
                'bureau — online, by mail, or by phone. Include your name, disputed item, reason, and supporting '
                'docs. Step 4: The bureau has 30 days to investigate (45 days if you provide additional info during '
                'investigation). Step 5: The bureau must notify you of results in writing and provide a free updated '
                'report if changes were made. If the dispute is denied, you can add a 100-word consumer statement '
                'to your report or escalate to the Consumer Financial Protection Bureau (CFPB).'
            ),
            "response": (
                '{"answer": "Under the **Fair Credit Reporting Act (FCRA)**, you can dispute errors on your credit report '
                'through these steps [0]:\\n\\n'
                '**Step 1:** Get your **free annual report** from **AnnualCreditReport.com** from all three bureaus — '
                '**Experian, Equifax, and TransUnion** [0]\\n'
                '**Step 2:** Identify the error and **gather supporting documents** (receipts, statements, correspondence) [0]\\n'
                '**Step 3:** File a dispute directly with the credit bureau — **online, by mail, or by phone** — '
                'including your name, the disputed item, reason, and supporting docs [0]\\n'
                '**Step 4:** The bureau has **30 days to investigate** (or **45 days** if you provide additional info during the investigation) [0]\\n'
                '**Step 5:** The bureau must notify you of results **in writing** and provide a **free updated report** if changes were made [0]\\n\\n'
                'If your dispute is **denied**, you can add a **100-word consumer statement** to your report or escalate to '
                'the **Consumer Financial Protection Bureau (CFPB)** [0].",'
                '"claims": ['
                '{"claim": "FCRA gives right to dispute inaccurate credit report info", "fact_index": 0},'
                '{"claim": "Free annual report from all 3 bureaus via AnnualCreditReport.com", "fact_index": 0},'
                '{"claim": "Can file dispute online, by mail, or by phone", "fact_index": 0},'
                '{"claim": "Bureau has 30 days to investigate (45 with additional info)", "fact_index": 0},'
                '{"claim": "Can add 100-word statement or escalate to CFPB if denied", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "How can I protect myself from bank scams?",
            "documents": (
                '[0] Title: How to Spot and Avoid Bank Scams\n'
                'Common bank scams include phishing emails, phone spoofing, fake check scams, and account takeover. '
                'Protect yourself: (1) Never share your PIN, password, or one-time codes with anyone — your bank '
                'will never ask for these by phone or email. (2) Enable two-factor authentication on all accounts. '
                '(3) Monitor accounts regularly and set up transaction alerts. (4) Be wary of unsolicited calls or '
                'emails claiming to be from your bank — hang up and call the number on the back of your card. '
                '(5) Use strong, unique passwords for each financial account. If you suspect fraud, contact your '
                'bank immediately, place a fraud alert on your credit file through any of the three bureaus (the '
                'one you contact must notify the other two), and file a report with the FTC at ReportFraud.ftc.gov. '
                'Under Regulation E, you have 60 days from your statement date to report unauthorized electronic '
                'transactions to limit liability.'
            ),
            "response": (
                '{"answer": "There are several key steps to protect yourself from bank scams [0]:\\n\\n'
                '**Common scam types:** phishing emails, phone spoofing, fake check scams, and account takeover [0]\\n\\n'
                '**Prevention steps:**\\n'
                '1. **Never share** your PIN, password, or one-time codes — your bank will never ask for these by phone or email [0]\\n'
                '2. **Enable two-factor authentication** on all accounts [0]\\n'
                '3. **Monitor accounts regularly** and set up **transaction alerts** [0]\\n'
                '4. Be wary of **unsolicited calls/emails** — hang up and call the number on the **back of your card** [0]\\n'
                '5. Use **strong, unique passwords** for each financial account [0]\\n\\n'
                '**If you suspect fraud:**\\n'
                '- Contact your **bank immediately** [0]\\n'
                '- Place a **fraud alert** through any of the three bureaus (they must notify the other two) [0]\\n'
                '- File a report with the **FTC at ReportFraud.ftc.gov** [0]\\n'
                '- Under **Regulation E**, you have **60 days** from your statement date to report unauthorized electronic transactions to limit liability [0]",'
                '"claims": ['
                '{"claim": "Common scams: phishing, phone spoofing, fake checks, account takeover", "fact_index": 0},'
                '{"claim": "Bank will never ask for PIN/password/one-time codes by phone or email", "fact_index": 0},'
                '{"claim": "One bureau contact must notify the other two about fraud alert", "fact_index": 0},'
                '{"claim": "File FTC report at ReportFraud.ftc.gov", "fact_index": 0},'
                '{"claim": "Regulation E: 60 days from statement to report unauthorized transactions", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "How do I remove PMI from my mortgage?",
            "documents": (
                '[0] Title: Removing Private Mortgage Insurance (PMI)\n'
                'Private Mortgage Insurance (PMI) is required when your down payment is less than 20% on a '
                'conventional loan. To remove PMI: (1) Request cancellation when your mortgage balance reaches '
                '80% of the original home value (20% equity based on purchase price). You must be current on '
                'payments with a good payment history. (2) Automatic termination: your servicer must cancel PMI '
                'when the balance reaches 78% of original value, as required by the Homeowners Protection Act '
                '(HPA) of 1998. (3) If your home has appreciated, you can request a new appraisal — if equity '
                'exceeds 20% based on current value and the loan is at least 2 years old, the servicer may agree '
                'to remove PMI. The appraisal typically costs $300-$500. FHA loans have different rules — mortgage '
                'insurance premium (MIP) on FHA loans originated after June 2013 lasts the life of the loan unless '
                'you refinance to a conventional mortgage.'
            ),
            "response": (
                '{"answer": "There are several ways to remove **Private Mortgage Insurance (PMI)** from a conventional loan [0]:\\n\\n'
                '**Option 1 — Request cancellation at 80%:**\\n'
                '- When your balance reaches **80% of original home value** (20% equity based on purchase price) [0]\\n'
                '- You must be **current on payments** with a **good payment history** [0]\\n\\n'
                '**Option 2 — Automatic termination at 78%:**\\n'
                '- Your servicer **must cancel PMI** when balance reaches **78% of original value** [0]\\n'
                '- Required by the **Homeowners Protection Act (HPA) of 1998** [0]\\n\\n'
                '**Option 3 — New appraisal (if home appreciated):**\\n'
                '- If equity exceeds **20% based on current value** and loan is at least **2 years old**, servicer may remove PMI [0]\\n'
                '- Appraisal typically costs **$300-$500** [0]\\n\\n'
                '**Important exception:** **FHA loans** have different rules — mortgage insurance premium (MIP) on FHA loans '
                'originated after **June 2013** lasts the **life of the loan** unless you refinance to a conventional mortgage [0].",'
                '"claims": ['
                '{"claim": "PMI required when down payment less than 20% on conventional loan", "fact_index": 0},'
                '{"claim": "Can request cancellation at 80% of original value with good payment history", "fact_index": 0},'
                '{"claim": "HPA of 1998 requires automatic termination at 78%", "fact_index": 0},'
                '{"claim": "Appraisal for appreciation-based removal costs $300-$500", "fact_index": 0},'
                '{"claim": "FHA MIP after June 2013 lasts life of loan unless refinanced", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "What are my rights under the FCRA?",
            "documents": (
                '[0] Title: Your Rights Under the Fair Credit Reporting Act\n'
                'The Fair Credit Reporting Act (FCRA) gives consumers several key rights: (1) Right to access your '
                'credit report — free once per year from each bureau through AnnualCreditReport.com, plus free if '
                'you are denied credit, unemployed and job-seeking, or on public assistance. (2) Right to dispute '
                'inaccurate or incomplete information — bureaus must investigate within 30 days. (3) Right to know '
                'who accessed your report — the "inquiries" section shows all pulls. (4) Right to consent — '
                'employers must get written permission before pulling your credit. (5) Right to sue — you can sue '
                'a bureau or furnisher in federal court for FCRA violations, with statutory damages of $100 to $1,000 '
                'per violation. (6) Outdated negative information (7+ years, 10 years for bankruptcies) must be removed.'
            ),
            "response": (
                '{"answer": "The **Fair Credit Reporting Act (FCRA)** grants you these specific rights [0]:\\n\\n'
                '1. **Right to access your credit report** — free once per year from each bureau at **AnnualCreditReport.com**, '
                'plus free if denied credit, unemployed and job-seeking, or on public assistance [0]\\n'
                '2. **Right to dispute** inaccurate or incomplete information — bureaus must investigate within **30 days** [0]\\n'
                '3. **Right to know who accessed your report** — the inquiries section shows all pulls [0]\\n'
                '4. **Right to consent** — employers must get **written permission** before pulling your credit [0]\\n'
                '5. **Right to sue** — you can sue in **federal court** for FCRA violations with statutory damages of **$100 to $1,000 per violation** [0]\\n'
                '6. **Outdated negative information** must be removed — **7+ years** for most items, **10 years** for bankruptcies [0]",'
                '"claims": ['
                '{"claim": "Free annual report from each bureau at AnnualCreditReport.com", "fact_index": 0},'
                '{"claim": "Also free if denied credit, unemployed, or on public assistance", "fact_index": 0},'
                '{"claim": "Bureaus must investigate disputes within 30 days", "fact_index": 0},'
                '{"claim": "Employers need written permission to pull credit", "fact_index": 0},'
                '{"claim": "Statutory damages $100-$1,000 per FCRA violation", "fact_index": 0},'
                '{"claim": "Negative info removed after 7 years, bankruptcies after 10", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
    ],

    # ===== NUMERICAL =====
    "numerical": [
        {
            "query": "How much does PMI cost and when can I stop paying it?",
            "documents": (
                '[0] Title: Understanding PMI Costs and Removal\n'
                'PMI typically costs between 0.5% and 1.5% of the original loan amount per year, paid monthly. '
                'On a $300,000 loan, that is $1,500 to $4,500 per year, or $125 to $375 per month. The exact '
                'cost depends on your credit score, loan-to-value ratio, and loan type. Borrowers with credit '
                'scores above 760 pay the lowest rates (around 0.3-0.5%), while scores below 680 can pay 1% or '
                'more. You can request PMI cancellation once you reach 20% equity (80% LTV), and your servicer '
                'must automatically remove it at 22% equity (78% LTV) under the Homeowners Protection Act.'
            ),
            "response": (
                '{"answer": "PMI costs depend on several factors [0]:\\n\\n'
                '**Typical cost:** **0.5% to 1.5%** of the original loan amount per year, paid monthly [0]\\n'
                '- On a **$300,000 loan**: **$1,500 to $4,500/year** or **$125 to $375/month** [0]\\n\\n'
                '**Cost varies by credit score:**\\n'
                '- Scores **above 760**: lowest rates at **~0.3-0.5%** [0]\\n'
                '- Scores **below 680**: can pay **1% or more** [0]\\n\\n'
                '**When you can stop paying:**\\n'
                '- **Request cancellation** at **20% equity (80% LTV)** [0]\\n'
                '- **Automatic removal** at **22% equity (78% LTV)** under the **Homeowners Protection Act** [0]",'
                '"claims": ['
                '{"claim": "PMI costs 0.5-1.5% of loan amount per year", "fact_index": 0},'
                '{"claim": "On $300K loan: $1,500-$4,500/year or $125-$375/month", "fact_index": 0},'
                '{"claim": "Scores above 760 pay ~0.3-0.5%", "fact_index": 0},'
                '{"claim": "Scores below 680 can pay 1% or more", "fact_index": 0},'
                '{"claim": "Request cancellation at 80% LTV, auto-removal at 78% LTV", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "What credit score do I need for different loan types?",
            "documents": (
                '[0] Title: Credit Score Requirements by Loan Type\n'
                'Different loan types have different minimum credit score requirements. Conventional mortgages '
                'generally require a minimum score of 620, though some lenders want 640-660 for better rates. '
                'FHA loans accept scores as low as 580 with 3.5% down payment, or 500 with 10% down. VA loans '
                'have no government-mandated minimum, but most lenders require 620. USDA loans typically require '
                '640. For auto loans, prime rates start around 660-720, subprime borrowers (below 620) face '
                'rates of 10-20% APR. Personal loans from banks usually need 660+, while online lenders may '
                'accept 580+. Credit cards for good rewards typically require 700+, while secured cards accept '
                'any score.'
            ),
            "response": (
                '{"answer": "Here are the minimum credit score requirements by loan type [0]:\\n\\n'
                '**Mortgages:**\\n'
                '- **Conventional:** minimum **620** (some lenders want **640-660** for better rates) [0]\\n'
                '- **FHA:** **580** with **3.5% down**, or **500** with **10% down** [0]\\n'
                '- **VA:** no government minimum, but most lenders require **620** [0]\\n'
                '- **USDA:** typically **640** [0]\\n\\n'
                '**Auto loans:**\\n'
                '- **Prime rates** start around **660-720** [0]\\n'
                '- **Subprime** (below 620): rates of **10-20% APR** [0]\\n\\n'
                '**Personal loans:**\\n'
                '- Banks: usually **660+** [0]\\n'
                '- Online lenders: may accept **580+** [0]\\n\\n'
                '**Credit cards:**\\n'
                '- **Good rewards cards:** typically **700+** [0]\\n'
                '- **Secured cards:** accept **any score** [0]",'
                '"claims": ['
                '{"claim": "Conventional mortgage minimum 620, some want 640-660", "fact_index": 0},'
                '{"claim": "FHA: 580 with 3.5% down or 500 with 10% down", "fact_index": 0},'
                '{"claim": "VA no government minimum, lenders want 620", "fact_index": 0},'
                '{"claim": "USDA typically requires 640", "fact_index": 0},'
                '{"claim": "Auto subprime below 620 face 10-20% APR", "fact_index": 0},'
                '{"claim": "Rewards credit cards typically need 700+, secured accept any", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "How much can I save by paying extra on my mortgage?",
            "documents": (
                '[0] Title: Benefits of Extra Mortgage Payments\n'
                'Making extra mortgage payments can save significant interest. On a $300,000 30-year mortgage '
                'at 7%, adding $200/month to your payment saves about $108,000 in interest and cuts the loan '
                'term by about 8 years. Even one extra payment per year (dividing your monthly payment by 12 '
                'and adding that to each check) saves about $48,000 and cuts 4 years off the loan. Rounding up '
                'from $1,996 to $2,100 saves about $27,000. Always confirm your servicer applies extra payments '
                'to principal, not future payments. Some loans have prepayment penalties — check your loan documents.'
            ),
            "response": (
                '{"answer": "Extra mortgage payments can produce significant savings [0]. On a **$300,000 30-year mortgage at 7%:**\\n\\n'
                '- **$200/month extra** → saves **~$108,000** in interest, cuts loan by **~8 years** [0]\\n'
                '- **1 extra payment/year** (divide monthly by 12, add to each check) → saves **~$48,000**, cuts **4 years** [0]\\n'
                '- **Rounding up** ($1,996 → $2,100) → saves **~$27,000** [0]\\n\\n'
                '**Important:** Always confirm your servicer applies extra payments to **principal, not future payments** [0]. '
                'Also check your loan documents for **prepayment penalties** [0].",'
                '"claims": ['
                '{"claim": "$200/month extra on $300K at 7% saves ~$108K and cuts 8 years", "fact_index": 0},'
                '{"claim": "One extra payment/year saves ~$48K and cuts 4 years", "fact_index": 0},'
                '{"claim": "Rounding up saves ~$27K", "fact_index": 0},'
                '{"claim": "Confirm servicer applies to principal not future payments", "fact_index": 0},'
                '{"claim": "Some loans have prepayment penalties", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "What are average car payments right now?",
            "documents": (
                '[0] Title: Average Car Payment Statistics\n'
                'The average monthly car payment for a new vehicle is approximately $726, while used cars average '
                'around $533 per month. The average loan term is 68 months for new cars and 72 months for used. '
                'Average interest rates are about 6.8% for new cars (for borrowers with good credit 700+) and '
                '11.5% for used cars. Borrowers with credit scores below 600 may face rates of 14% or higher. '
                'Financial experts recommend keeping your total car costs (payment, insurance, gas, maintenance) '
                'below 15-20% of your take-home pay. A common guideline is the 20/4/10 rule: 20% down, 4-year '
                'loan max, total costs under 10% of gross income.'
            ),
            "response": (
                '{"answer": "Here are the current average car payment figures [0]:\\n\\n'
                '**Monthly payments:**\\n'
                '- **New vehicles:** ~**$726/month** [0]\\n'
                '- **Used vehicles:** ~**$533/month** [0]\\n\\n'
                '**Loan terms:**\\n'
                '- New: average **68 months** [0]\\n'
                '- Used: average **72 months** [0]\\n\\n'
                '**Interest rates:**\\n'
                '- New (good credit 700+): ~**6.8%** [0]\\n'
                '- Used: ~**11.5%** [0]\\n'
                '- Below 600 credit score: **14% or higher** [0]\\n\\n'
                '**Affordability guidelines:**\\n'
                '- Keep total car costs below **15-20%** of take-home pay [0]\\n'
                '- **20/4/10 rule:** **20% down**, **4-year max** loan, total costs under **10% of gross income** [0]",'
                '"claims": ['
                '{"claim": "Average new car payment ~$726/month, used ~$533/month", "fact_index": 0},'
                '{"claim": "Average term 68 months new, 72 months used", "fact_index": 0},'
                '{"claim": "Rates ~6.8% new (700+ credit), ~11.5% used", "fact_index": 0},'
                '{"claim": "Below 600 credit: 14% or higher rates", "fact_index": 0},'
                '{"claim": "20/4/10 rule: 20% down, 4-year max, 10% gross income", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
    ],

    # ===== SYNTHESIS =====
    "synthesis": [
        {
            "query": "How does my credit score affect both my mortgage rate and my car loan?",
            "documents": (
                '[0] Title: Credit Scores and Mortgage Rates\n'
                'Your credit score significantly impacts mortgage rates. Borrowers with scores of 760+ typically get '
                'the best rates — about 0.5-1.5% lower than those with scores around 620. On a $300,000 30-year '
                'mortgage, a 1% rate difference means roughly $60,000 more in interest over the loan. Most '
                'conventional loans require 620 minimum, FHA requires 580 (3.5% down) or 500 (10% down).\n'
                '[1] Title: Auto Loan Rates by Credit Score\n'
                'Auto loan rates vary dramatically by credit tier. Excellent credit (750+): 4-6% APR. Good credit '
                '(700-749): 6-9%. Fair (650-699): 9-13%. Poor (below 650): 14-20% or higher. On a $30,000 car '
                'loan over 60 months, the difference between 5% and 15% APR is about $8,700 in extra interest. '
                'Subprime auto lenders may also require larger down payments (10-20%).'
            ),
            "response": (
                '{"answer": "Your credit score has a major impact on both mortgage and auto loan costs:\\n\\n'
                '**Mortgage impact [0]:**\\n'
                '- Scores of **760+** get the best rates — about **0.5-1.5% lower** than scores around 620 [0]\\n'
                '- On a **$300K 30-year mortgage**, a **1% rate difference** = ~**$60,000** more in total interest [0]\\n'
                '- Minimums: conventional **620**, FHA **580** (3.5% down) or **500** (10% down) [0]\\n\\n'
                '**Auto loan impact [1]:**\\n'
                '- **Excellent (750+):** 4-6% APR [1]\\n'
                '- **Good (700-749):** 6-9% [1]\\n'
                '- **Fair (650-699):** 9-13% [1]\\n'
                '- **Poor (below 650):** 14-20% or higher [1]\\n'
                '- On a **$30K/60-month** loan, the difference between **5% and 15% APR** = ~**$8,700** extra interest [1]\\n'
                '- Subprime lenders may require **10-20% down** [1]\\n\\n'
                'In both cases, improving your score before applying can save thousands to tens of thousands of dollars [0][1].",'
                '"claims": ['
                '{"claim": "760+ gets mortgage rates 0.5-1.5% lower than 620", "fact_index": 0},'
                '{"claim": "1% mortgage rate difference = ~$60K on $300K loan", "fact_index": 0},'
                '{"claim": "Auto excellent 750+: 4-6%, poor below 650: 14-20%+", "fact_index": 1},'
                '{"claim": "5% vs 15% on $30K auto loan = ~$8,700 extra", "fact_index": 1},'
                '{"claim": "Subprime auto lenders may require 10-20% down", "fact_index": 1}'
                '],"inferences": [{"inference": "Improving score before applying saves thousands to tens of thousands",'
                '"based_on": "Rate differences documented for both loan types", "fact_indices": [0, 1]}],"gaps": null}'
            ),
        },
        {
            "query": "What should I know about budgeting and building credit as a first-time bank customer?",
            "documents": (
                '[0] Title: Budgeting Basics for Beginners\n'
                'Start with the 50/30/20 rule: 50% of after-tax income for needs (rent, food, utilities), 30% for '
                'wants (entertainment, dining out), and 20% for savings and debt repayment. Track spending for one '
                'month to establish your baseline. Set up automatic transfers to savings on payday. Build a $1,000 '
                'emergency fund first, then aim for 3-6 months of expenses. Use budgeting apps or a simple spreadsheet.\n'
                '[1] Title: Building Credit from Scratch\n'
                'If you have no credit history, start with a secured credit card — you put down a deposit ($200-$500) '
                'that becomes your credit limit. Use it for small purchases and pay the full balance every month. After '
                '6-12 months of on-time payments, you may qualify for an unsecured card. Other options: become an '
                'authorized user on a family member\'s card, or get a credit-builder loan from a credit union. '
                'Payment history (35%) and utilization (30%) are the two biggest factors in your FICO score. Keep '
                'utilization below 30% — ideally below 10%.'
            ),
            "response": (
                '{"answer": "As a first-time bank customer, here\'s what to know about both budgeting and building credit:\\n\\n'
                '**Budgeting [0]:**\\n'
                '- Follow the **50/30/20 rule:** **50%** needs, **30%** wants, **20%** savings/debt [0]\\n'
                '- **Track spending** for one month to establish a baseline [0]\\n'
                '- Set up **automatic transfers** to savings on payday [0]\\n'
                '- Build a **$1,000 emergency fund** first, then aim for **3-6 months** of expenses [0]\\n\\n'
                '**Building credit [1]:**\\n'
                '- Start with a **secured credit card** — deposit **$200-$500** as your credit limit [1]\\n'
                '- Use for small purchases and **pay full balance** every month [1]\\n'
                '- After **6-12 months** of on-time payments, you may qualify for an unsecured card [1]\\n'
                '- Other options: **authorized user** on family member\'s card, or **credit-builder loan** from credit union [1]\\n'
                '- Biggest FICO factors: **payment history (35%)** and **utilization (30%)** [1]\\n'
                '- Keep utilization **below 30%** — ideally **below 10%** [1]",'
                '"claims": ['
                '{"claim": "50/30/20 rule: 50% needs, 30% wants, 20% savings/debt", "fact_index": 0},'
                '{"claim": "Build $1,000 emergency fund first, then 3-6 months expenses", "fact_index": 0},'
                '{"claim": "Secured card deposit $200-$500 becomes credit limit", "fact_index": 1},'
                '{"claim": "Payment history 35% and utilization 30% are biggest FICO factors", "fact_index": 1},'
                '{"claim": "Keep utilization below 30%, ideally below 10%", "fact_index": 1}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "How do escrow, property taxes, and PMI work together in my mortgage payment?",
            "documents": (
                '[0] Title: Understanding Escrow Accounts\n'
                'An escrow account is managed by your mortgage servicer to pay property taxes and homeowners '
                'insurance on your behalf. Each month, a portion of your mortgage payment goes into escrow. The '
                'servicer analyzes the account annually and adjusts your monthly amount if taxes or insurance '
                'change. You may receive an escrow refund if the account builds a surplus (lenders can only hold '
                'a 2-month cushion under RESPA).\n'
                '[1] Title: Property Tax and Mortgage\n'
                'Property taxes vary widely — typically 0.5% to 2.5% of assessed value annually. On a $400,000 '
                'home at 1.5%, that is $6,000/year or $500/month added to your payment. Some borrowers choose to '
                'pay taxes directly to save the escrow cushion, but this option usually requires 20%+ equity.\n'
                '[2] Title: PMI Basics\n'
                'PMI (0.5-1.5% of loan annually) is added to your monthly payment when your down payment is '
                'under 20%. On a $320,000 loan at 0.8%, PMI costs ~$213/month. Combined with escrow, your '
                'total monthly payment includes: principal + interest + escrow (taxes + insurance) + PMI.'
            ),
            "response": (
                '{"answer": "Your monthly mortgage payment has several components that work together:\\n\\n'
                '**Total payment = Principal + Interest + Escrow (taxes + insurance) + PMI** [2]\\n\\n'
                '**Escrow [0]:**\\n'
                '- Managed by your servicer to pay **property taxes and homeowners insurance** [0]\\n'
                '- Analyzed **annually** — monthly amount adjusts if taxes or insurance change [0]\\n'
                '- Lenders can only hold a **2-month cushion** under **RESPA** [0]\\n'
                '- You may receive a **refund** if the account builds a surplus [0]\\n\\n'
                '**Property taxes [1]:**\\n'
                '- Typically **0.5% to 2.5%** of assessed value annually [1]\\n'
                '- On a **$400,000 home at 1.5%**: **$6,000/year** or **$500/month** [1]\\n'
                '- Can pay directly (without escrow) if you have **20%+ equity** [1]\\n\\n'
                '**PMI [2]:**\\n'
                '- Required when down payment is **under 20%** [2]\\n'
                '- Costs **0.5-1.5%** of loan amount annually [2]\\n'
                '- On a **$320K loan at 0.8%**: ~**$213/month** [2]",'
                '"claims": ['
                '{"claim": "Escrow pays property taxes and insurance, analyzed annually", "fact_index": 0},'
                '{"claim": "RESPA limits escrow cushion to 2 months", "fact_index": 0},'
                '{"claim": "Property taxes typically 0.5-2.5% of assessed value", "fact_index": 1},'
                '{"claim": "$400K home at 1.5% = $6,000/year or $500/month in taxes", "fact_index": 1},'
                '{"claim": "PMI on $320K at 0.8% costs ~$213/month", "fact_index": 2}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "I have a 520 credit score and want to buy a car — what are my options and how can I improve my score first?",
            "documents": (
                '[0] Title: Buying a Car with Bad Credit\n'
                'With a credit score under 580, you are considered a subprime borrower. Options include: subprime '
                'auto lenders (expect 15-25% APR), buy-here-pay-here dealerships (convenient but very high rates '
                'and limited recourse), credit union auto loans (often more flexible than banks, rates may start '
                'around 8-12% for fair credit), or having a co-signer with good credit. A larger down payment '
                '(20%+) can offset a low score and reduce the amount financed.\n'
                '[1] Title: Improving a Credit Score in the 500 Range\n'
                'To improve a score around 520: (1) Pay all bills on time — payment history is 35% of your score. '
                '(2) Pay down credit card balances below 30% utilization, ideally below 10%. (3) Check reports for '
                'errors and dispute them — 1 in 5 reports has an error per FTC study. (4) Avoid opening new accounts '
                'unnecessarily. (5) Consider a secured card to build positive history. Most people see 30-50 point '
                'improvement within 3-6 months of consistent good habits.'
            ),
            "response": (
                '{"answer": "With a **520 credit score**, here are your car-buying options and how to improve first:\\n\\n'
                '**Current options (subprime borrower, score under 580) [0]:**\\n'
                '- **Subprime auto lenders:** expect **15-25% APR** [0]\\n'
                '- **Buy-here-pay-here dealerships:** convenient but very high rates and limited recourse [0]\\n'
                '- **Credit union auto loans:** often more flexible, rates may start **8-12%** for fair credit [0]\\n'
                '- **Co-signer** with good credit [0]\\n'
                '- **Larger down payment (20%+)** can offset low score [0]\\n\\n'
                '**How to improve your score first [1]:**\\n'
                '1. **Pay all bills on time** — payment history is **35%** of your score [1]\\n'
                '2. Pay down balances below **30% utilization**, ideally **below 10%** [1]\\n'
                '3. **Check reports for errors** and dispute them — **1 in 5** reports has an error per FTC [1]\\n'
                '4. **Avoid opening** new accounts unnecessarily [1]\\n'
                '5. Consider a **secured card** to build positive history [1]\\n\\n'
                'Most people see **30-50 point improvement** within **3-6 months** of consistent good habits [1].",'
                '"claims": ['
                '{"claim": "Under 580 is subprime; expect 15-25% APR from subprime lenders", "fact_index": 0},'
                '{"claim": "Credit union rates may start 8-12% for fair credit", "fact_index": 0},'
                '{"claim": "Larger down payment 20%+ can offset low score", "fact_index": 0},'
                '{"claim": "Payment history is 35% of score", "fact_index": 1},'
                '{"claim": "1 in 5 reports has an error per FTC study", "fact_index": 1},'
                '{"claim": "30-50 point improvement in 3-6 months with good habits", "fact_index": 1}'
                '],"inferences": [],"gaps": null}'
            ),
        },
    ],

    # ===== DEFINITION =====
    "definition": [
        {
            "query": "What is an amortized loan?",
            "documents": (
                '[0] Title: Understanding Amortized Loans\n'
                'An amortized loan has fixed periodic payments that cover both principal and interest over the loan '
                'term. Early payments are mostly interest — on a 30-year mortgage, the first payment might be 80% '
                'interest and 20% principal. Over time, the interest portion decreases and the principal portion '
                'increases. Common amortized loans include mortgages, auto loans, and personal loans. The '
                'amortization schedule shows exactly how much of each payment goes to principal vs interest. '
                'Non-amortized alternatives include interest-only loans (lower initial payments but principal '
                'isn\'t reduced) and balloon loans (small payments then a large lump sum at the end).'
            ),
            "response": (
                '{"answer": "An **amortized loan** has **fixed periodic payments** that cover both principal and interest '
                'over the full loan term [0].\\n\\n'
                '**How it works:**\\n'
                '- Early payments are **mostly interest** — on a 30-year mortgage, the first payment might be **80% interest** '
                'and **20% principal** [0]\\n'
                '- Over time, the **interest portion decreases** and the **principal portion increases** [0]\\n'
                '- The **amortization schedule** shows exactly how much goes to principal vs interest [0]\\n\\n'
                '**Common examples:** mortgages, auto loans, and personal loans [0]\\n\\n'
                '**Non-amortized alternatives:**\\n'
                '- **Interest-only loans** — lower initial payments but principal isn\'t reduced [0]\\n'
                '- **Balloon loans** — small payments then a **large lump sum** at the end [0]",'
                '"claims": ['
                '{"claim": "Amortized loans have fixed payments covering principal and interest", "fact_index": 0},'
                '{"claim": "First payment on 30-year mortgage may be 80% interest, 20% principal", "fact_index": 0},'
                '{"claim": "Interest portion decreases over time, principal increases", "fact_index": 0},'
                '{"claim": "Interest-only loans don\'t reduce principal", "fact_index": 0},'
                '{"claim": "Balloon loans have small payments then large lump sum", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "How does compound interest work?",
            "documents": (
                '[0] Title: Understanding Compound Interest\n'
                'Compound interest is interest calculated on both the initial principal and the accumulated interest '
                'from previous periods. Unlike simple interest (calculated only on principal), compound interest '
                'grows your money exponentially. For example, $10,000 at 5% compounded annually becomes $10,500 '
                'after year 1, $11,025 after year 2, and $16,289 after 10 years. The same amount at simple interest '
                'would only be $15,000 after 10 years. Compounding frequency matters: daily compounding earns '
                'slightly more than monthly, which earns more than annually. The Rule of 72 provides a quick '
                'estimate: divide 72 by the interest rate to get the approximate years to double your money (72/5 = '
                '~14.4 years at 5%).'
            ),
            "response": (
                '{"answer": "**Compound interest** is interest calculated on both the **initial principal** and '
                '**accumulated interest** from previous periods — unlike simple interest which only applies to '
                'principal [0].\\n\\n'
                '**Example at 5% annually on $10,000:**\\n'
                '- Year 1: **$10,500** [0]\\n'
                '- Year 2: **$11,025** [0]\\n'
                '- Year 10: **$16,289** (vs only **$15,000** with simple interest) [0]\\n\\n'
                '**Key details:**\\n'
                '- **Compounding frequency matters:** daily > monthly > annually [0]\\n'
                '- **Rule of 72:** divide 72 by the rate to estimate years to double your money [0]\\n'
                '  - At 5%: **72 / 5 = ~14.4 years** to double [0]",'
                '"claims": ['
                '{"claim": "Compound interest calculated on principal plus accumulated interest", "fact_index": 0},'
                '{"claim": "$10K at 5% compound: $10,500 yr1, $11,025 yr2, $16,289 yr10", "fact_index": 0},'
                '{"claim": "Simple interest on same: only $15,000 after 10 years", "fact_index": 0},'
                '{"claim": "Daily compounding earns more than monthly, monthly more than annual", "fact_index": 0},'
                '{"claim": "Rule of 72: divide 72 by rate for years to double (72/5 ≈ 14.4)", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "What is a safe deposit box and how does it work?",
            "documents": (
                '[0] Title: Safe Deposit Boxes at Your Bank\n'
                'A safe deposit box is a secured storage container held inside a bank\'s vault. You rent the box '
                '(typically $20-$200/year depending on size) and store important items like birth certificates, '
                'property deeds, jewelry, or collectibles. Access requires two keys — yours and the bank\'s — and '
                'you must present ID each visit. Boxes come in sizes from 2x5 inches to 10x10 inches or larger. '
                'Important: safe deposit box contents are NOT insured by FDIC. Consider a separate insurance rider '
                'for valuables. Bank hours limit access — you can\'t get items during emergencies when the bank is '
                'closed. Do not store your only copy of a will (may need court order to access after death), '
                'passports (may need on short notice), or cash (not FDIC insured and earns no interest).'
            ),
            "response": (
                '{"answer": "A **safe deposit box** is a secured container inside a bank\'s vault that you rent for storing '
                'important items [0].\\n\\n'
                '**How it works:**\\n'
                '- Costs typically **$20-$200/year** depending on size [0]\\n'
                '- Sizes range from **2x5 inches to 10x10 inches** or larger [0]\\n'
                '- Access requires **two keys** (yours and the bank\'s) plus **photo ID** each visit [0]\\n\\n'
                '**Good for storing:** birth certificates, property deeds, jewelry, collectibles [0]\\n\\n'
                '**Important caveats:**\\n'
                '- Contents are **NOT insured by FDIC** — consider a separate insurance rider for valuables [0]\\n'
                '- **Limited by bank hours** — no access during emergencies when bank is closed [0]\\n'
                '- **Do NOT store:** your only copy of a will (may need court order after death), passports (may need '
                'on short notice), or cash (not insured and earns no interest) [0]",'
                '"claims": ['
                '{"claim": "Safe deposit boxes cost $20-$200/year depending on size", "fact_index": 0},'
                '{"claim": "Requires two keys (yours and bank\'s) plus ID each visit", "fact_index": 0},'
                '{"claim": "Contents NOT insured by FDIC", "fact_index": 0},'
                '{"claim": "Don\'t store only will copy, passports, or cash", "fact_index": 0},'
                '{"claim": "Access limited to bank hours", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "Explain how zoning works",
            "documents": (
                '[0] Title: Understanding Zoning Laws\n'
                'Zoning is a system of land-use regulations set by local governments that divides a municipality '
                'into zones — typically residential, commercial, industrial, and agricultural. Each zone has rules '
                'about what can be built, building height and size, lot coverage, setbacks from property lines, '
                'parking requirements, and population density. Zoning affects property value: a home next to a '
                'commercial zone may be worth less. You can request a zoning variance (exception) from the local '
                'zoning board if you want to use property differently than the zone allows — for example, operating '
                'a home business in a residential zone. Variances require a public hearing and are not guaranteed. '
                'Non-conforming uses (properties that existed before a zoning change) are typically grandfathered in '
                'but cannot be expanded.'
            ),
            "response": (
                '{"answer": "**Zoning** is a system of land-use regulations set by **local governments** that divides a '
                'municipality into designated zones [0].\\n\\n'
                '**Main zone types:** residential, commercial, industrial, and agricultural [0]\\n\\n'
                '**Each zone regulates:**\\n'
                '- What can be **built** [0]\\n'
                '- **Building height and size** [0]\\n'
                '- **Lot coverage** and **setbacks** from property lines [0]\\n'
                '- **Parking requirements** and **population density** [0]\\n\\n'
                '**Practical impacts:**\\n'
                '- Affects **property value** — e.g., a home next to a commercial zone may be worth less [0]\\n'
                '- You can request a **zoning variance** (exception) from the local board for different use, '
                'such as a **home business in a residential zone** [0]\\n'
                '- Variances require a **public hearing** and are **not guaranteed** [0]\\n'
                '- **Non-conforming uses** (existed before zoning change) are typically **grandfathered in** '
                'but **cannot be expanded** [0]",'
                '"claims": ['
                '{"claim": "Zoning divides municipality into residential, commercial, industrial, agricultural zones", "fact_index": 0},'
                '{"claim": "Zones regulate building height, lot coverage, setbacks, parking, density", "fact_index": 0},'
                '{"claim": "Zoning affects property value", "fact_index": 0},'
                '{"claim": "Variances require public hearing and are not guaranteed", "fact_index": 0},'
                '{"claim": "Non-conforming uses grandfathered but cannot be expanded", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "What is escrow and why do I need it?",
            "documents": (
                '[0] Title: Escrow Accounts Explained\n'
                'An escrow account is a holding account managed by your mortgage servicer. Each month, part of your '
                'mortgage payment goes into escrow to cover property taxes and homeowners insurance. The servicer '
                'then pays these bills when they come due. This protects the lender by ensuring taxes and insurance '
                'stay current — unpaid taxes can lead to a lien on the property, and lapsed insurance leaves the '
                'collateral unprotected. Most lenders require escrow for borrowers with less than 20% equity. The '
                'servicer reviews the account annually and may adjust your monthly escrow amount. Under RESPA, '
                'lenders can hold a maximum 2-month cushion. If there is a surplus, you receive an escrow refund; '
                'if there is a shortage, your payment may increase.'
            ),
            "response": (
                '{"answer": "An **escrow account** is a holding account managed by your mortgage servicer where part of '
                'your monthly payment is collected to cover **property taxes** and **homeowners insurance** [0].\\n\\n'
                '**How it works:**\\n'
                '- Servicer collects a portion of each mortgage payment into escrow [0]\\n'
                '- Servicer **pays tax and insurance bills** when they come due [0]\\n'
                '- Account is **reviewed annually** — monthly amount may be adjusted [0]\\n\\n'
                '**Why it\'s required:**\\n'
                '- Protects the lender: unpaid taxes can lead to a **lien on the property** [0]\\n'
                '- Lapsed insurance leaves **collateral unprotected** [0]\\n'
                '- Most lenders require escrow for borrowers with **less than 20% equity** [0]\\n\\n'
                '**Consumer protections:**\\n'
                '- Under **RESPA**, lenders can hold a maximum **2-month cushion** [0]\\n'
                '- **Surplus** → you receive an escrow refund [0]\\n'
                '- **Shortage** → your monthly payment may increase [0]",'
                '"claims": ['
                '{"claim": "Escrow account collects for property taxes and insurance", "fact_index": 0},'
                '{"claim": "Unpaid taxes can lead to property lien", "fact_index": 0},'
                '{"claim": "Most lenders require escrow with less than 20% equity", "fact_index": 0},'
                '{"claim": "RESPA limits cushion to 2 months", "fact_index": 0},'
                '{"claim": "Surplus gets refunded, shortage increases payment", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
    ],

    # ===== ELIGIBILITY =====
    "eligibility": [
        {
            "query": "Can I buy a car with bad credit?",
            "documents": (
                '[0] Title: Buying a Car with Bad Credit\n'
                'With a credit score under 580, you are considered a subprime borrower. Options include: subprime '
                'auto lenders (expect 15-25% APR), buy-here-pay-here dealerships (convenient but very high rates '
                'and limited recourse), credit union auto loans (often more flexible than banks, rates may start '
                'around 8-12% for fair credit), or having a co-signer with good credit. A larger down payment '
                '(20%+) can offset a low score and reduce the amount financed. Scores below 500 will have very '
                'limited options — most lenders won\'t approve without a co-signer or substantial down payment.'
            ),
            "response": (
                '{"answer": "Yes, you can buy a car with bad credit, but your options and costs differ significantly [0]:\\n\\n'
                '**Score thresholds:**\\n'
                '- **Under 580:** considered a **subprime borrower** [0]\\n'
                '- **Below 500:** very limited options — most lenders won\'t approve without a co-signer or substantial down payment [0]\\n\\n'
                '**Available options:**\\n'
                '- **Subprime auto lenders:** expect **15-25% APR** [0]\\n'
                '- **Buy-here-pay-here dealerships:** convenient but **very high rates** and limited recourse [0]\\n'
                '- **Credit union auto loans:** often more flexible, rates may start **8-12%** for fair credit [0]\\n\\n'
                '**Ways to improve your chances:**\\n'
                '- **Co-signer** with good credit [0]\\n'
                '- **Larger down payment (20%+)** to offset low score and reduce amount financed [0]",'
                '"claims": ['
                '{"claim": "Under 580 is subprime borrower", "fact_index": 0},'
                '{"claim": "Below 500 most lenders won\'t approve without co-signer or substantial down payment", "fact_index": 0},'
                '{"claim": "Subprime lenders charge 15-25% APR", "fact_index": 0},'
                '{"claim": "Credit union rates may start 8-12% for fair credit", "fact_index": 0},'
                '{"claim": "20%+ down payment can offset low score", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "What credit score do I need for an FHA loan?",
            "documents": (
                '[0] Title: FHA Loan Requirements\n'
                'FHA loans are government-backed mortgages with more flexible requirements than conventional loans. '
                'Minimum credit score: 580 with 3.5% down payment, or 500-579 with 10% down payment. Scores below '
                '500 are not eligible. Debt-to-income ratio (DTI) should generally be below 43%, though some lenders '
                'accept up to 50% with compensating factors. Compared to conventional loans (which typically require '
                '620+), FHA is more accessible but requires mortgage insurance premium (MIP) for the life of the loan '
                'if down payment is less than 10%. FHA also requires the property to meet certain safety and habitability '
                'standards via an FHA appraisal.'
            ),
            "response": (
                '{"answer": "Here are the credit score requirements and key qualifications for an **FHA loan** [0]:\\n\\n'
                '**Credit score thresholds:**\\n'
                '- **580+** → eligible with **3.5% down payment** [0]\\n'
                '- **500-579** → eligible with **10% down payment** [0]\\n'
                '- **Below 500** → **not eligible** [0]\\n\\n'
                '**Other requirements:**\\n'
                '- **DTI ratio** generally below **43%** (some lenders accept up to **50%** with compensating factors) [0]\\n'
                '- Property must pass an **FHA appraisal** for safety and habitability standards [0]\\n\\n'
                '**Trade-offs vs conventional:**\\n'
                '- More accessible than conventional loans (which require **620+**) [0]\\n'
                '- Requires **mortgage insurance premium (MIP)** for the **life of the loan** if down payment is less than 10% [0]",'
                '"claims": ['
                '{"claim": "FHA requires 580+ for 3.5% down or 500-579 for 10% down", "fact_index": 0},'
                '{"claim": "Below 500 not eligible for FHA", "fact_index": 0},'
                '{"claim": "DTI generally below 43%, up to 50% with compensating factors", "fact_index": 0},'
                '{"claim": "MIP required for life of loan if down payment less than 10%", "fact_index": 0},'
                '{"claim": "Conventional loans typically require 620+", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "Can bad credit stop me from getting a job?",
            "documents": (
                '[0] Title: Bad Credit and Employment\n'
                'Employers in many states can check your credit report (not your score) as part of the hiring process, '
                'but there are important protections. Under the Fair Credit Reporting Act (FCRA), employers must get '
                'your written consent before pulling your credit report. If they decide not to hire you based on the '
                'report, they must provide a pre-adverse action notice, a copy of the report, and a summary of your '
                'rights. Several states and cities have banned or restricted employer credit checks — including '
                'California, Colorado, Illinois, New York City, and others. These laws typically still allow checks '
                'for financial-sector or government positions. Bad credit alone usually won\'t disqualify you from '
                'most jobs, but significant red flags like bankruptcy or collections may raise concerns for roles '
                'involving financial responsibility.'
            ),
            "response": (
                '{"answer": "Bad credit can affect your job prospects, but there are significant protections [0]:\\n\\n'
                '**What employers can see:**\\n'
                '- They check your **credit report** (not your actual score) [0]\\n\\n'
                '**FCRA protections:**\\n'
                '- Employers must get your **written consent** before pulling your report [0]\\n'
                '- If they decide not to hire based on the report, they must provide a **pre-adverse action notice**, '
                'a **copy of the report**, and a **summary of your rights** [0]\\n\\n'
                '**State restrictions:**\\n'
                '- Several states/cities have **banned or restricted** employer credit checks — including '
                '**California, Colorado, Illinois, New York City**, and others [0]\\n'
                '- These laws typically still allow checks for **financial-sector or government positions** [0]\\n\\n'
                '**Bottom line:**\\n'
                '- Bad credit alone **usually won\'t disqualify** you from most jobs [0]\\n'
                '- Significant red flags like **bankruptcy or collections** may raise concerns for roles involving **financial responsibility** [0]",'
                '"claims": ['
                '{"claim": "Employers check credit report, not score", "fact_index": 0},'
                '{"claim": "FCRA requires written consent before employer credit check", "fact_index": 0},'
                '{"claim": "Must provide pre-adverse action notice if not hired based on report", "fact_index": 0},'
                '{"claim": "CA, CO, IL, NYC and others ban or restrict employer credit checks", "fact_index": 0},'
                '{"claim": "Bad credit alone usually won\'t disqualify from most jobs", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
        {
            "query": "Who can be on a joint high-yield savings account?",
            "documents": (
                '[0] Title: Joint High-Yield Savings Accounts\n'
                'A joint high-yield savings account allows two or more people to share ownership of a savings account '
                'with a competitive APY. Requirements: all account holders must typically be at least 18 years old '
                'and U.S. residents. Most banks allow 2 account holders, though some permit up to 4. Each holder '
                'needs a valid Social Security Number (SSN) or Individual Taxpayer Identification Number (ITIN). '
                'All holders have equal access to deposit and withdraw funds. Joint accounts are common among '
                'married couples, domestic partners, parents and adult children, or business partners. FDIC '
                'insurance covers each co-owner separately — up to $250,000 per depositor, per bank. So a joint '
                'account with 2 holders is insured up to $500,000 total.'
            ),
            "response": (
                '{"answer": "Here are the requirements for who can be on a **joint high-yield savings account** [0]:\\n\\n'
                '**Eligibility requirements:**\\n'
                '- Must be at least **18 years old** [0]\\n'
                '- Must be a **U.S. resident** [0]\\n'
                '- Each holder needs a valid **SSN or ITIN** [0]\\n\\n'
                '**Number of holders:**\\n'
                '- Most banks allow **2 account holders** [0]\\n'
                '- Some banks permit up to **4** [0]\\n\\n'
                '**Common joint account holders:** married couples, domestic partners, parents and adult children, '
                'or business partners [0]\\n\\n'
                '**Key benefits:**\\n'
                '- All holders have **equal access** to deposit and withdraw funds [0]\\n'
                '- **FDIC insurance** covers each co-owner separately — **$250,000 per depositor** [0]\\n'
                '- A joint account with 2 holders is insured up to **$500,000 total** [0]",'
                '"claims": ['
                '{"claim": "Account holders must be 18+ and U.S. residents", "fact_index": 0},'
                '{"claim": "Each holder needs SSN or ITIN", "fact_index": 0},'
                '{"claim": "Most banks allow 2 holders, some up to 4", "fact_index": 0},'
                '{"claim": "All holders have equal access to deposit and withdraw", "fact_index": 0},'
                '{"claim": "FDIC covers $250K per depositor, $500K total for 2-holder joint account", "fact_index": 0}'
                '],"inferences": [],"gaps": null}'
            ),
        },
    ],
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_examples_for_type(query_type: str) -> list[dict]:
    """Return the few-shot examples for the given query type bucket."""
    return EXAMPLES.get(query_type, EXAMPLES["definition"])


def format_examples_block(examples: list[dict]) -> str:
    """Format a list of few-shot examples into a prompt block."""
    parts = ["EXAMPLES:"]
    for ex in examples:
        parts.append(
            f"\nQuestion: {ex['query']}\n"
            f"Documents:\n{ex['documents']}\n\n"
            f"Response:\n{ex['response']}"
        )
    parts.append("\nEND OF EXAMPLES.")
    return "\n".join(parts)
