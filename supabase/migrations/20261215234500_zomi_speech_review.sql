alter table public.zomi_speech_submissions
  add column reviewed_at timestamptz,
  add column reviewer_code text,
  add column transcript text,
  add column speaker_code text,
  add column duration_ms integer,
  add column review_reason text,
  add constraint zomi_speech_review_metadata check (
    (reviewed_at is null and reviewer_code is null and transcript is null
      and speaker_code is null and duration_ms is null and review_reason is null)
    or
    (reviewed_at is not null and received_at is not null and reviewer_code is not null
      and reviewer_code ~ '^[a-z0-9][a-z0-9_-]{1,39}$'
      and (
        (review_status = 'accepted' and transcript is not null
          and char_length(btrim(transcript)) between 1 and 1000
          and duration_ms is not null and duration_ms between 1000 and 20000
          and speaker_code is not null and speaker_code ~ '^[a-z0-9][a-z0-9_-]{1,39}$'
          and review_reason is null)
        or
        (review_status = 'rejected' and transcript is null and duration_ms is null
          and speaker_code is null and review_reason is not null and review_reason in
          ('test', 'quality', 'wrong_language', 'privacy', 'consent', 'speaker_unknown', 'duration'))
      ))
  );

create function public.review_zomi_speech_submission(
  p_id uuid, p_reviewer_code text, p_decision text,
  p_transcript text default null, p_speaker_code text default null,
  p_duration_ms integer default null, p_reason text default null
) returns boolean
language plpgsql security invoker set search_path = ''
as $$
begin
  if p_decision is null or p_decision not in ('accepted', 'rejected') then
    raise exception 'Choose accepted or rejected.';
  end if;

  update public.zomi_speech_submissions
    set review_status = p_decision,
        reviewed_at = current_timestamp,
        reviewer_code = p_reviewer_code,
        transcript = btrim(p_transcript),
        speaker_code = p_speaker_code,
        duration_ms = p_duration_ms,
        review_reason = p_reason
  where id = p_id and received_at is not null and review_status = 'pending'
    and exists (
      select 1 from storage.objects
      where bucket_id = 'zomi-speech-intake'
        and name = zomi_speech_submissions.object_path
    );
  return found;
end;
$$;

revoke all on function public.review_zomi_speech_submission(uuid,text,text,text,text,integer,text)
from public, anon, authenticated, service_role;

create policy "Zomi Speech reviews are private" on public.zomi_speech_submissions
as restrictive for all to anon, authenticated
using (false) with check (false);
