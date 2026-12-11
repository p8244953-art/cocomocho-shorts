# cocomocho Shorts: one run = one Short, made and uploaded

Every scheduled run follows this file exactly. One run makes ONE Short and uploads it to the
cocomocho YouTube channel (@cocomochooo) through the Zapier YouTube connector.

## Channel style (do not change without the owner's say-so)

- Niche: engineering facts. Giant machines, trains, ships, planes, bridges, tunnels, dams, ports,
  factories, rockets. Indian projects often (people love them), world ones too.
- Format (FACT RADAR style, never copied): one question hook in big Hindi text on top
  ("...कैसे बना?!", "...क्यों डालते हैं?!", "...अंदर क्या है?!"), photo full screen, red arrows on the part
  being explained, 1 to 3 big numbers, short yellow Hindi captions, end card "cocomocho / सब्सक्राइब करो".
- Language: Hindi. `spoken` is written in Devanagari, numbers in words. Captions are short Devanagari.
- Voice: Kokoro `hm_omega` (Apache-2.0, fine for monetised use). Never switch to a non-commercial voice.
- Length: 35 to 55 seconds, 9 to 12 lines, each line 6 to 16 words.

## Steps

1. **Setup.** `bash setup.sh` (must print SETUP_OK).
2. **Pick a topic.** Read `log.json`. Never repeat a topic or a near-duplicate already logged.
   Pick a question a curious Indian viewer would ask about a real, specific machine or structure.
3. **Research.** Use web search. Every number and claim needs a reliable source (official body,
   manufacturer, major newspaper, Wikipedia only as a lead). Two sources for the headline numbers.
   If a fact cannot be confirmed, drop it. No rumours, no "world's biggest" unless a source says so.
   Avoid politics, religion, accidents with deaths, military weapons, and anything medical.
4. **Photos.** `python3 engine/short.py search <words>`; pick 3 to 5 photos whose licence is
   public domain, CC0, CC BY, CC BY-SA or GODL-India (the tool refuses NC/ND). Prefer photos of the
   actual subject. A photo of a similar machine gets `"representative": true` (shows "प्रतीकात्मक तस्वीर").
   Never use photos of people as the subject, never logos as the hero. Set `focus` so the subject
   sits in the 9:16 crop.
5. **Write** `runs/<YYYY-MM-DD>-<n>/script.json` (schema at the top of `engine/short.py`).
   Line 1 = the hook question spoken. Last line = END shot: "ऐसी ही मज़ेदार इंजीनियरिंग के लिए, सब्सक्राइब करो।"
   Put a `sources` list (URL per fact) in script.json. Use `MAP` only for a real route or places,
   with `map.places` as [name, x, y] fractions, schematic.
6. **Build.** `python3 engine/short.py photos runs/...` then `voice`, then `probe`.
   Read `out/sheet.jpg` and fix anything wrong: arrow not on the subject (arrow x,y are fractions
   of the 9:16 frame; its tip lands there), caption cut off, big number over the subject, wrong photo.
   Re-probe until right, then `build`. Check `short.mp4` exists and lasts 35 to 58 s (ffprobe).
7. **Publish the file.** Commit `runs/<id>/short.mp4`, `script.json`, `credits.txt` and push to the
   public repo. The video URL for Zapier is
   `https://raw.githubusercontent.com/<owner>/<repo>/main/runs/<id>/short.mp4`.
   Check it answers 200 before uploading.
8. **Upload** with the Zapier tool `youtube_upload_video`:
   - title: the hook question + " #shorts" (under 90 chars, Hindi, no clickbait lies)
   - description: 2 to 3 Hindi lines about the video, then the photo credits from `credits.txt`
     (CC BY/BY-SA require them), then 3 to 5 hashtags
   - tags: 8 to 12 Hindi + English tags
   - privacy_status: public; made_for_kids: false; category: Science & Technology (resolve the id);
     default_language and default_audio_language: hi; notify_subscribers: true
9. **Log.** Append to `log.json`: date, time, topic, title, Shorts link `https://www.youtube.com/shorts/<video_id>` (not watch?v=), sources. Commit, push.
10. **Report** in one short message: title, the /shorts/ link, and anything skipped. The file must stay 1080x1920 and under 3 minutes, or YouTube will not treat it as a Short. If any step fails
    (research thin, no free photos, upload error), do not upload a weaker video: log the failure and stop.
