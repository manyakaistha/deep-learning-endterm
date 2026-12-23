# Deep Learning end-term prep

A dark, client-side study site for the IITM BS Deep Learning end term. It is for someone who has not studied and has little time.

**Open it:** https://manyakaistha.github.io/deep-learning-endterm/

- **Lessons**, ordered by marks in recent end terms. Each one teaches the prerequisites first, then works through real questions. Topics are labelled Must know, Should know or If time allows.
- **Practice**, using only real past-paper questions. Take a 50-mark mock mixed like recent papers, drill one topic, sit a whole paper, or redo what you got wrong.
- **Past papers**, to search and filter by topic, paper and type.
- **Ask AI**, which opens your question and its solution as a prompt in the AI chat you use.

Progress stays in your browser. There is no account or server.

## Where the questions come from

`data/bank.json` holds 443 questions from 24 papers: 386 from 20 end terms, and 57 from quizzes. Quiz questions are used only where they help with end-term topics. Answers are the official answer keys. The worked solutions are AI-written. Each was first solved without the key, then compared with it.

Some official keys look wrong or depend on something the question leaves out. `data/flags.json` lists each one. The site explains the problem next to the question, accepts both answers where both are fair, and keeps those with a disputed answer out of mocks and drills.

The May 2026 afternoon paper is kept out of lessons, mocks and drills until you attempt it, so you can use it as a final test.

## Work on it

```sh
npm ci
npm run build            # writes _site/
npm test                 # marking and mock-paper rules
npm run check            # links, anchors, images and maths in the built site
npm run e2e              # drives installed Google Chrome through the whole site
```

| Path | What it is |
| :-- | :-- |
| `content/` | Home page, formula sheet and lessons, in Markdown |
| `data/` | Question bank, topic labels, routing and answer-key notes |
| `site-assets/` | Browser code, styles and question figures |
| `scripts/` | Build and checks. The `.py` scripts made the bank from the original PDFs, which are not in this repository |

Pushing to `main` publishes the site.
