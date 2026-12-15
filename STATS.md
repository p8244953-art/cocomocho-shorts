# Daily views report (runs once a day, ~23:47 IST)

Goal: keep the owner's Sheet up to date with every video posted and its views on YouTube, Instagram, Facebook.
This run ONLY reads stats and writes the Sheet. It never posts, edits, or deletes anything on any platform.

## Sheet
- Sheet id: 3cea1b09-1a7c-4528-bc06-2f9108f5c44b (Claude Docs connector, engine "workbook", node dffbb68d-96ab)
- Call `mcp__Claude_Docs__guide(items=["topic.sheets"])` first. Every read/update carries
  ref {"object":"node","id":"dffbb68d-96ab"}, container {"kind":"project","id":"3cea1b09-1a7c-4528-bc06-2f9108f5c44b"}, engine "workbook".
- Tab "Views Report", header row 1, columns:
  A Date | B Slot | C Topic | D YouTube (markdown link, title -> /shorts/<id>) | E YT Views | F YT Likes |
  G Instagram (markdown link "Reel" -> permalink) | H IG Views | I IG Likes | J IG Comments |
  K Facebook (text, e.g. "Posted (engfact)") | L FB Views | M Total Views (formula =SUM(E<r>,H<r>,L<r>)) | N Last updated (IST "YYYY-MM-DD HH:MM")
- Tab "Best" has formulas only. Do not touch it.
- Tab "Aaj ke Shorts": update rows 2-5 (Subah, Dopahar, Shaam, Raat) for TODAY: column D Status (dropdown: Live / Aane wala / Fail),
  column E Short = markdown link to that slot's Short. Keep columns A-C as they are.
- Do not change anything the owner wrote outside these cells. Read before writing; use the latest revision as base.

## Steps
1. `git pull` the repo, read log.json. Every entry with a `youtube` link must have a row (match on the YouTube id in column D).
   Add rows for new entries at the bottom (Date, Slot name from slot 1-4 = Subah/Dopahar/Shaam/Raat, short English topic, links).
2. YouTube (videos from both channels: cocomocho until 2026-12-15, Eng Fact after; videos.list by id works for both
   with the default connection): `youtube_make_api_get_request` GET https://www.googleapis.com/youtube/v3/videos part=statistics, id=<comma list>
   (all ids in the sheet, max 50 per call). Write viewCount -> E, likeCount -> F.
3. Instagram (@eng_fact_, IG user id 17841451789891254 ONLY; never 17841473532226057):
   instagram_for_business_make_api_get_request GET https://graph.facebook.com/v21.0/17841451789891254/media
   fields=id,permalink,timestamp,like_count,comments_count limit=50. Match by permalink (log.json `instagram`) or by timestamp
   within 2 hours of that run. Write like_count -> I, comments_count -> J, link -> G.
   Views: try GET https://graph.facebook.com/v21.0/<media id>/insights metric=views. On 2026-12-13 this returned
   "(#10) Application does not have permission" (Zapier's Instagram app has no insights scope). If it still fails, leave H blank. Never guess.
4. Facebook (engfact Page 1522858324241633 ONLY): facebook_pages_page_post_insights with page 1522858324241633, the post id
   (resolve via the post_id dynamic enum, match the caption to the topic), metrics ["post_impressions_unique","post_video_views"]
   -> if a views number comes back write it to L. If it returns insightsAvailable:false, leave L blank and K = "Posted (engfact)".
5. Column N = now in IST for every row you refreshed. Refresh all rows from the last 30 days.
6. Read the Best tab back and report in Hinglish with SendUserMessage (2-4 lines): today's videos, total views per platform, the best video.
</content>
</invoke>
