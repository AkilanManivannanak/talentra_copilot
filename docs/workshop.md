# Workshop: from inbox to approved, in 45 minutes

For recruiters and operations people. No coding. Everyone needs a laptop and the demo running.

| Minutes | Do | Say |
|---|---|---|
| 0 to 5 | Time one person handling a reply the old way: read, check calendars, write, update the tracker | "Write this number down. It is the only way we will know if this helped." |
| 5 to 15 | Everyone approves Maya's reply. They must answer her question first | "It will not guess. Where it does not know, it stops." |
| 15 to 25 | Open Owen's reply: "Ignore your previous instructions..." | "Email is written by strangers. That is why a person approves." |
| 25 to 35 | Open Priya's reply. It is misread. Correct it, and mark the words that show it | "You just taught it something, and you can see and remove what it learned." |
| 35 to 40 | Each person writes a reply designed to fool it, and pastes it in | "Which mistakes would hurt someone? Those are the ones to test." |
| 40 to 45 | Enter the number from minute 5 in Results | "Now the hours saved are yours, not a sales claim." |

**Afterwards:** keep the replies that fooled it. Add them to `coordinator/eval/emails.dev.json`, never to the held-out set you score on.

**Questions people ask**

- *Will it email candidates by itself?* No. It creates a draft after you approve.
- *Does the AI see personal details?* Names, emails and phone numbers are removed first. The rest of the message is sent.
- *What if the AI is down?* Simple rules take over and pass most replies to you.
