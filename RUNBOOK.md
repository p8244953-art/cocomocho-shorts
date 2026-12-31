# Eng Fact Shorts: one run = one Short, made and uploaded to YouTube (Eng Fact), Instagram (@eng_fact_) and the Facebook Page engfact

Every scheduled run follows this file exactly. One run makes ONE Short and uploads it to the
**Eng Fact** YouTube channel (channel id UCK588er8Y9ms6PUUXMvuHcA, handle @engfact-q6n) through the Zapier
YouTube connector. Since 2026-12-15 Eng Fact is Zapier's DEFAULT YouTube connection (id 0268f359-289b-8860-a97b-89d3dfdc73f5).
Do NOT upload to the old channel cocomocho (UC_BQjPIbgiQliznHh8dNUNg, Zapier connection 0260d596-...): the owner
moved to Eng Fact because cocomocho's old foreign audience killed Shorts-feed reach. Connections "YouTube #2/#3/#4" have no channel: never use them.

## Channel style (do not change without the owner's say-so)

- Niche: engineering facts. Giant machines, trains, ships, planes, bridges, tunnels, dams, ports,
  factories, rockets. Indian projects often (people love them), world ones too.
- Format (FACT RADAR style, never copied), on moving VIDEO CLIPS: one question hook in big Hindi text on top
  ("...कैसे बना?!", "...क्यों डालते हैं?!", "...अंदर क्या है?!"), photo full screen, red arrows on the part
  being explained (only where the subject stays in place), 1 to 3 big numbers, short yellow Hindi captions, the "फ़ॉलो करो" line at the end.
- Language: Hindi. `spoken` is written in Devanagari, numbers in words. Captions are short Devanagari.
- Voice: ElevenLabs **Samay - Clear Social Media Explainer** (voice_id `SgjhfihPlST9xrf1Z8gG`, model `eleven_v4`),
  the owner's paid Starter plan (commercial use allowed). Fallback when credits are short: Kokoro `hm_omega`
  (Apache-2.0). Never use any other voice, and never a non-commercial one.
- Length: 24 to 30 seconds (owner, 27 Dec 2026: 37 s Shorts were watched only ~50%), 5 to 7 lines, each line 5 to 11 words,
  about 65 to 85 spoken words in all. Short Shorts get watched to the end and replayed,
  which is what the Shorts feed rewards. Cut every line that does not move the story.
- NO separate end card. The last line is the payoff on a clip, said in a way that leads back into the first line
  (a loop: e.g. the first line asks "...कैसे?", the last line gives the answer) so viewers rewatch, and then closes
  with "रोज़ ऐसे राज़ खोलते हैं, वीडियो को लाइक करो, कमेंट में बताओ अगला राज़ किसका खोलें, और अभी फ़ॉलो करो!".
  The engine shows a small "ENG FACT • सब्सक्राइब" sticker over the last line by itself. Do not add an END shot.

## Hook rules for virality

- The first 1.5 seconds decide everything: line 1 is the question, spoken fast, with the most
  striking photo and an arrow already on screen.
- Hook text 3 to 6 words, ends with ?!
- A big number appears within the first 10 seconds.
- No intro, no "नमस्ते दोस्तों". The owner wants EVERY video to end with this spoken line (changed 29 Dec 2026 to a stronger, honest follow line: we really post several a day; no number in it, 31 Dec 2026; also asks for a like and a comment, owner 31 Dec 2026. It is ~5 s, so keep the rest of the script short enough that the whole Short stays within 30 s), as the last words of
  the last line, after the payoff: "रोज़ ऐसे राज़ खोलते हैं, वीडियो को लाइक करो, कमेंट में बताओ अगला राज़ किसका खोलें, और अभी फ़ॉलो करो!" (same audio goes to YouTube, Instagram and
  Facebook, so it says फ़ॉलो on all three). Keep the whole video within 24 to 30 seconds including it.
- The caption under line 1 must NOT repeat the hook text on top: put the most surprising fact or number there.

## Steps

1. **Setup.** `bash setup.sh` (must print SETUP_OK).
2. **Pick a VIRAL topic.** Read `log.json`. Never repeat a topic or a near-duplicate already logged.
   - **FIRST: follow OUR OWN winners (owner, 28 Dec 2026: "jo video jyada achhi perform kari, aise hi topic pe
     reel banana").** Before anything else, read our own numbers: Zapier `youtube_make_api_get_request` GET
     https://youtubeanalytics.googleapis.com/v2/reports with ids=channel==MINE, startDate = 21 days ago,
     endDate = yesterday, metrics=views,averageViewPercentage, dimensions=video, sort=-views, maxResults=8,
     and match the video ids to titles in log.json. Take the top 5 (ignore videos under 48 h old and the
     Chenab documentary). The new topic MUST be in the same family as one of them: same kind of object
     (ship / train / plane / road / ropeway...) or the same question style, but a NEW thing, never a repeat.
     Log `"based_on": "<winner title> (<views> views)"`.
     Winners as of 28 Dec 2026 (views): Trucks on Train Konkan RoRo 2310, Sacrificial Zinc Anode on ship hull
     1478, Ship Bow Thruster 1375, Banker Engine Kasara Ghat 1360, Airplane De-icing 1257, Static Wicks on wings
     1244, Railway bridge guard rails 1243, Kashi Ropeway 1216. The pattern that wins: "a strange part you SEE on a
     train / ship / plane / ropeway - why is it there?", India-first where possible. Examples in that family:
     ship bulbous bow, train coupler / CBC, aircraft winglets, pantograph, railway expansion joints, ship plimsoll
     line, ghat section catch sidings. Avoid what flopped: tunnel lights, runway grooves, dam spillway (under 80 views).
   Then check what is going viral right now (only to pick WITHIN that family):
   - Zapier `youtube_find_video` with order=viewCount, published_after = 30 days ago, region_code IN,
     relevance_language hi, video_duration short, for 3 to 5 niche queries (e.g. "कैसे बना", "engineering",
     "train", "ship", "machine", "bridge", "kyon hota hai"). Note the topics with the most views.
   - Web search for engineering news in India this week (new bridge, tunnel, train, ship, rocket, record).
   - Prefer topics that are (a) in the news now, or (b) proven formats from the top results, but always
     with YOUR OWN question, script and photos, never a copy of another channel's video.
   - Good viral questions: something everyone has seen but nobody knows ("ट्रेन के पहियों में गैप क्यों?",
     "समुद्र में पुल के खंभे कैसे खड़े होते हैं?"), a giant number ("दुनिया की सबसे बड़ी मशीन"), or a
     surprise ("हवाई जहाज़ के टायर में नाइट्रोजन क्यों?").
   - **SATURATION CHECK (owner's #1 rule since 2026-12-14: our Shorts got ~0 views from the Shorts feed).**
     For the topic you picked, run `youtube_find_video` (or the YouTube API search) with the plain Hindi question,
     region IN, short videos. If 8 or more Hindi Shorts already ask the same question (e.g. "bullet train ki naak
     lambi kyun" had 25+), DROP it and pick another. Viewers have seen it and swipe away.
   - **Prefer fresh, India-first topics nobody has explained yet**: a new Indian project or record in the news this
     month (Vande Bharat sleeper, Sudarshan Setu, Chenab, Atal Tunnel, Mumbai Coastal Road, Navi Mumbai airport,
     ISRO missions, Pamban, bullet train corridor progress), or a daily-life Indian thing ("रेलवे क्रॉसिंग का गेट",
     "ट्रक के पीछे Horn OK Please", "मेट्रो के दरवाज़े"). A unique angle on a known topic is fine if the question is new.
   - Write the chosen topic and why it should do well (the evidence, incl. the saturation count) into script.json as `why_viral`.
   Then check the facts are solid enough for a Short; if not, take the next topic.
3. **Research.** Use web search. Every number and claim needs a reliable source (official body,
   manufacturer, major newspaper, Wikipedia only as a lead). Two sources for the headline numbers.
   If a fact cannot be confirmed, drop it. No rumours, no "world's biggest" unless a source says so.
   Avoid politics, religion, accidents with deaths, military weapons, and anything medical.
4. **Visuals: OUR OWN GRAPHICS + VIDEO CLIPS.** The owner wants moving video, not still photos. YouTube limits
   reach for "reused content", so every Short must also carry visuals that exist nowhere else:
   - **2 or 3 lines per video use `"shot": "INFO"`** (engine-drawn animated blueprint graphics, original to us).
     Put the line's numbers in an `info` block instead of `big`:
     `{"kind": "counter", "value": 400, "unit": "मीटर", "label": "<short Hindi label>", "decimals": 0}` (a number counts up),
     `{"kind": "compare", "a": ["<thing>", 73], "b": ["<our subject>", 366], "unit": "मीटर"}` (bars; the last is yellow;
     compare with something Indians know: कुतुब मीनार 73 m, एफिल टावर 330 m, क्रिकेट पिच 20 m, बस 12 m, हाथी 6 टन),
     `{"kind": "steps", "items": ["<2-4 words>", "...", "..."]}` (how it works, 3-4 steps).
     Never two INFO lines in a row; never INFO for line 1 (the hook needs real motion). Check them on the probe sheet.
   - **If Wikimedia Commons answers 429 / "too busy" for more than 15 minutes** (happened 2026-12-15 for a whole run):
     do NOT give up the slot. Build the Short from the engine's own graphics only: every line uses `"shot": "INFO"`
     (counter / compare / steps; line 1 may be INFO here, use a strong counter or compare for the hook), no credits
     needed except voice. Log `"visuals": "graphics-only (Commons 429)"`. The owner prefers a graphics Short to no Short.
   - Avoid clips from TV channels or studios even if CC-licensed (ZDF/Terra X, BBC, DW, news): they are also on
     YouTube and get matched as reused content. Prefer clips filmed by individuals, agencies (NASA, ISRO, US Navy,
     Indian Railways/PIB) and Wikimedia contributors.
   - `python3 engine/short.py search_video <words>` lists Commons videos with size, length and licence.
     Try 4 to 8 searches (the subject's name, the machine type, the place, in English). Prefer clips of the actual
     subject; a clip of a similar machine or place gets `"representative": true`.
   - Use 2 to 4 clips for the other lines, a new clip every 1 to 2 lines (cuts keep eyes on screen); the first clip must be the most
     striking motion you have (water blast, launch, giant machine moving), already moving in frame 1., each line's shot a clip where one fits. Licences: public domain, CC0, CC BY, CC BY-SA or
     GODL-India only (the tool refuses NC/ND). At least 720p if possible; avoid clips whose subject is a person's face,
     slideshows, clips with burned-in text, titles or watermarks anywhere in the part you use (check the probe sheet),
     and news-channel footage.
   - In script.json list them under `clips`: `{"id","commons","start","dur","focus","representative"}`, where
     `start` is the second where the good part begins and `dur` how long to take (>= the lines that use it).
     A line can start later in a clip with `"clip_from": <seconds>`.
   - Only where no fitting clip exists, use a photo (`python3 engine/short.py search <words>`), same licence rules.
   - A clip or photo of a similar machine/place is fine with `"representative": true` (shows "प्रतीकात्मक तस्वीर").
5. **Write** `runs/<YYYY-MM-DD>-s<slot>/script.json` (slot 1 to 4 from your task; if that folder already exists, add `-b`, never overwrite an existing run) (schema at the top of `engine/short.py`).
   Line 1 = the hook question spoken. No END shot: the last line is a normal clip shot whose `spoken` ends with the
   payoff and then "रोज़ ऐसे राज़ खोलते हैं, वीडियो को लाइक करो, कमेंट में बताओ अगला राज़ किसका खोलें, और अभी फ़ॉलो करो!" (see Channel style).
   **Thumbnail / cover (`thumb` in script.json).** The owner wants strong thumbnails. The engine makes `thumb.jpg`
   AND uses it as the first 0.3 s of the video, so Instagram, Facebook and the Shorts feed pick it as the cover.
   `"thumb": {"shot": "<clip or photo id>", "t": <sec in that clip>, "zoom": 1.0-1.6, "center": [x, y],
   "top": "<2-3 word tag, e.g. place/name>", "main": ["<line 1, 2-4 words>", "<line 2, 2-4 words, ends ?! >"],
   "big": "<number + unit in Hindi, e.g. 26 मीटर ऊपर!>", "big_xy": [0.5, 0.62-0.70], "arrows": [[x, y, angle]]}`
   Rules: the most dramatic frame of the subject (huge machine, ship, rocket, bridge), filling the frame (use zoom and
   center); no burned-in text, faces or watermarks in that frame; main text is a curiosity question, not the answer;
   max 8 words in `main`; one big number; one arrow pointing AT the subject; keep `big` above 0.72 of the height
   (the app's buttons and caption cover the bottom and the right edge).
   Put a `sources` list (URL per fact) in script.json. Use `MAP` only for a real route or places,
   with `map.places` as [name, x, y] fractions, schematic.
6. **Voice.**
   - Text: `python3 engine/short.py el_prompt runs/...` prints every `spoken` line, one per line.
   - Price it: ElevenLabs `creative_generate_speech` with that text, voice_id `SgjhfihPlST9xrf1Z8gG`,
     model_id `eleven_v4`, generations_count 1, `estimate_only: true`. Then `account_get_usage`:
     remaining = character_limit - character_count.
   - If remaining >= 1.3 x the estimate: call it again for real (same arguments, no estimate_only, ONE call,
     never retried), wait ~15 s, call `creative_get_flow_run_status` once (again only if not finished), and write
     its `media[0]` object (it has `url` and `words`) to `runs/.../audio/el.json`. Then
     `python3 engine/short.py voice_el runs/...` (downloads at once; the link expires).
   - Otherwise, or if voice_el fails (word count mismatch, download error): `python3 engine/short.py voice runs/...`
     (Kokoro) and note "Kokoro fallback" in the log. Do not generate a second ElevenLabs take.
7. **Build.** `python3 engine/short.py clips runs/...` and `photos runs/...` (if any), then `probe`.
   Read `out/sheet.jpg` and fix anything wrong: arrow not on the subject (arrow x,y are fractions
   of the 9:16 frame; its tip lands there), caption cut off, big number over the subject, wrong photo.
   Re-probe until right, then `build`. Check `short.mp4` exists and lasts 24 to 31 s (ffprobe); if longer, cut lines and rebuild.
   `build` also writes `thumb.jpg` (or run `python3 engine/short.py thumb runs/...` alone). Read thumb.jpg and fix it
   until a stranger would stop scrolling: subject big and sharp, text readable at phone size, arrow on the subject,
   nothing important under the bottom 25%. Rebuild after any change (the cover is the video's first frame too).
   The description's credits come from `credits.txt`, which names the voice used.
8. **Publish the file.** Commit `runs/<id>/short.mp4`, `thumb.jpg` (git add -f), `script.json`, `credits.txt` and push to the
   public repo. The video URL for Zapier is
   `https://raw.githubusercontent.com/<owner>/<repo>/main/runs/<id>/short.mp4`.
   Check it answers 200 before uploading.
9. **Upload** with the Zapier tool `youtube_upload_video`:
   - title: what people search, in English words they type, then the Hindi hook, then #shorts, under 90 chars,
     no clickbait lies. Example: "Rocket Launch Water Secret 🚀 | रॉकेट पर पानी क्यों? #shorts"
   - description line 1: one sentence with the searchable names (machine, place, project) in English and Hindi
   - description: 2 to 3 Hindi lines about the video, then the photo credits from `credits.txt`
     (CC BY/BY-SA require them), then 3 to 5 hashtags. Log `voice` (ElevenLabs Samay or Kokoro fallback) and credits left
   - tags: 8 to 12 Hindi + English tags
   - privacy_status: public; made_for_kids: false; category: Science & Technology (resolve the id);
     default_language and default_audio_language: hi; notify_subscribers: true
   - Right after the upload, CHECK the channel: GET https://www.googleapis.com/youtube/v3/videos part=snippet id=<new id>
     must show channelId UCK588er8Y9ms6PUUXMvuHcA (Eng Fact). If it shows anything else, log it as a failure and stop
     (do not post to Instagram/Facebook) so the owner can fix the connection.
   - **YouTube upload budget (owner's Zapier is on a Pro TRIAL: ~5 YouTube uploads per rolling 24 h, and failed
     tries seem to count and extend the block).** Before ANY youtube_upload_video call, count in log.json the upload
     attempts (successful uploads by their time_ist + every time in `youtube_attempts_ist`) in the last 24 hours.
     If that count is 4 or more, do NOT call it: log `"youtube_pending": true` with the reason and go on to Instagram
     and Facebook. Log every attempt you make in `youtube_attempts_ist` ("YYYY-MM-DD HH:MM" IST).
   - **If the YouTube upload itself fails** (429 Too Many Requests / "throttled", as on 2026-12-15):
     do NOT retry in this run. STILL do Instagram (9b) and Facebook (9c), and log `"youtube_pending": true`.
     **ONE YouTube upload per run, and the NEW Short goes first** (owner, 27 Dec 2026: old pending uploads were
     blocking new ones and two uploads 3 minutes apart competed with each other). So in each run:
     a) Upload this run's new Short. Make no other YouTube upload call in this run, success or failure.
     b) Never upload two videos within 3 hours of each other: if log.json shows a successful YouTube upload less than
        3 hours ago, skip YouTube this run and mark the new Short pending.
     c) A pending entry is uploaded only by a later run whose own new Short could not be made (no new video), and only
        if it is under 48 hours old. When an entry with `youtube_pending: true` is older than 48 hours, set
        `youtube_pending: false` and `"youtube": "skipped (stale backlog, owner 27 Dec 2026)"`; it stays on Instagram/Facebook.
     On success set `youtube_pending: false` and its `youtube` link.
   - Then set the custom thumbnail: Zapier `youtube_update_video_thumbnail` with video_id and `thumbnail` = the raw
     link of `runs/<id>/thumb.jpg` (under 2 MB). Needs the channel to be phone-verified; if it fails ("verify"/forbidden), log it and go on: the cover is the video's first frame anyway.
9b. **Instagram Reel (same video, eng_fact_ branding).** After the YouTube upload:
   - Build the Instagram copy: `SHORT_CHANNEL=eng_fact_ SHORT_CTA=फ़ॉलो SHORT_OUT=reel_ig.mp4 python3 engine/short.py build runs/...`
     (same clips, voice and captions; only the sticker says "eng_fact_ • फ़ॉलो"). Then make the light copy that
     Instagram and Facebook actually get (Instagram times out processing 1080p files through Zapier):
     `ffmpeg -y -i runs/.../reel_ig.mp4 -vf scale=720:1280 -c:v libx264 -preset veryfast -crf 24 -maxrate 3500k -bufsize 7000k -pix_fmt yuv420p -r 30 -c:a aac -b:a 128k -ac 2 -ar 48000 -movflags +faststart runs/.../reel_ig_720.mp4`
     Commit and push `reel_ig_720.mp4` (git add -f), check its raw.githubusercontent.com link answers 200.
   - Post with the Zapier tool `instagram_for_business_publish_video` (selected_api InstagramBusinessCLIAPI):
     `video` = the raw link of **reel_ig_720.mp4**, `instagramPageId` = **17841451789891254** (this is @eng_fact_).
   - If it answers "Video is still processing", do NOT send it again at once: wait 2 minutes, run `new_media`, and
     only if the Reel is not there, send it ONE more time. Never post the same Reel twice.
     **NEVER use 17841473532226057: that is the owner's clinic account @dr.vaibhav_moghariya.**
   - caption: line 1 the Hindi hook + one emoji; line 2-3 the payoff fact in Hindi; then "Follow @eng_fact_ for daily
     engineering facts 🚀"; then the photo/video credits from credits.txt (licences require them); then 8 to 12
     hashtags (#engineering #engineeringfacts #hindifacts #reels #indianrailways ... topic-specific ones).
   - Then run `new_media` (read) with the same instagramPageId and check the newest item's `username` is `eng_fact_`
     and note its `permalink`. If the post failed, log the error; the YouTube upload still counts.
9c. **Facebook Page video (same file as Instagram).** After the Instagram post:
   - Post `reel_ig_720.mp4` (its raw.githubusercontent.com link) with the Zapier tool `facebook_pages_create_page_video`
     (selected_api FacebookV2CLIAPI): `page` = **1522858324241633** (the "engfact" Page, the only Page Zapier can see;
     never any other Page), `title` = the Hindi hook, `description` = the same text as the Instagram caption.
   - If it fails, log the error; YouTube and Instagram still count.
10. **Log.** Append to `log.json`: date, time, topic, title, Shorts link `https://www.youtube.com/shorts/<video_id>` (not watch?v=), Instagram permalink (or the Instagram error), Facebook post id (or the Facebook error), sources, plus `slot` (1-4) and `ig_media_id` if known. Commit, push.
    Then add this video's row to the owner's Sheet tab "Views Report" as STATS.md describes (links, YT views 0), and set
    this slot's row in tab "Aaj ke Shorts" to Live with the /shorts/ link (or Fail). Views are refreshed by the daily STATS run.
    In the slot 1 (subah) run only, first reset rows 3-5 of "Aaj ke Shorts" (Dopahar, Shaam, Raat): D = "Aane wala", E = empty, since they still hold yesterday's status.
11. **Report** in one short message: title, the /shorts/ link, and anything skipped. The file must stay 1080x1920 and under 3 minutes, or YouTube will not treat it as a Short. If any step fails
    (research thin, no free photos, upload error), do not upload a weaker video: log the failure and stop.
