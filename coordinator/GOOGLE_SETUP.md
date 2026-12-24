# Connect Google

About 15 minutes, once per team. Use the team's own recruiting mailbox.

1. In the [Google Cloud console](https://console.cloud.google.com), create a project.
2. Turn on the **Gmail API** and the **Google Calendar API**.
3. Set up the consent screen. Choose **Internal** if the team uses Google Workspace.
4. Create an OAuth client of type **Web application**. Add this redirect address:
   `http://localhost:8787/google/callback`, or the same path on your live address.
5. Put the client id and secret in `.env`, with `APP_URL` and a `SECRET_KEY` of 24 characters or more.
6. Restart, open **Results**, and choose **Connect Google**. Tick every box.
7. Ask each interviewer to share free/busy with that mailbox. The app says when one has not.

**If the team is not on Workspace**, the consent screen has to be External. In Testing mode Google ends the
connection after 7 days, so someone reconnects weekly. That is fine for a two-week trial.

## What it can and cannot do

| It can | It cannot |
|---|---|
| Read mail from candidates you have written to through the app, sent after you wrote | Open other mail. Google's permission is wider than this; the limit is in `server/google.ts` |
| Save drafts in the right thread | Send email. There is no send call in the code |
| See when interviewers are busy | See what their events are |
| Add approved interviews to this mailbox's own calendar, and remove them if plans change | Change calendars this mailbox does not own |

**Calendar invites:** by default the event is added and Google emails nobody. Set `CALENDAR_INVITES=send` to have Google email the candidate and interviewer after a person approves.

The Google key is encrypted in the database. **Disconnect** deletes it and tells Google to cancel it.
