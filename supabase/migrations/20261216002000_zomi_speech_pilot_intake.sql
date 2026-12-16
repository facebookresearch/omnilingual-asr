alter table public.zomi_speech_submissions
  add column pilot_clip_id text,
  drop constraint zomi_speech_submissions_consent_version_check,
  add constraint zomi_speech_consent_scope check (
    (consent_version = 'zomi-speech-training-v1' and pilot_clip_id is null)
    or (consent_version = 'zomi-speech-evaluation-v1' and pilot_clip_id is not null
        and pilot_clip_id ~ '^pilot-s(0[1-9]|1[0-2])-0[1-5]$')
  );

create function public.reserve_zomi_speech_submission(
  p_id uuid, p_audio_sha256 text, p_object_path text, p_mime_type text, p_audio_bytes integer,
  p_consent_version text, p_pilot_clip_id text
) returns text
language plpgsql security invoker set search_path = ''
as $$
declare
  prior public.zomi_speech_submissions%rowtype;
begin
  perform pg_catalog.pg_advisory_xact_lock(97042011);
  select * into prior from public.zomi_speech_submissions where id = p_id;
  if found then
    if prior.audio_sha256 <> p_audio_sha256 or prior.object_path <> p_object_path
       or prior.consent_version is distinct from p_consent_version
       or prior.pilot_clip_id is distinct from p_pilot_clip_id then
      return 'conflict';
    end if;
    if prior.received_at is not null then
      return 'received';
    end if;
    return 'reserved';
  end if;

  if (select count(*) from public.zomi_speech_submissions
      where created_at >= now() - interval '1 minute') >= 20
    or (select count(*) from public.zomi_speech_submissions
        where created_at >= now() - interval '24 hours') >= 200
    or (select coalesce(sum(audio_bytes), 0) from public.zomi_speech_submissions)
       + p_audio_bytes > 1000000000 then
    return 'limited';
  end if;

  insert into public.zomi_speech_submissions
    (id, consent_version, audio_sha256, object_path, mime_type, audio_bytes, pilot_clip_id)
  values
    (p_id, p_consent_version, p_audio_sha256, p_object_path, p_mime_type, p_audio_bytes, p_pilot_clip_id);
  return 'reserved';
end;
$$;

revoke all on function public.reserve_zomi_speech_submission(uuid,text,text,text,integer,text,text)
from public, anon, authenticated;
grant execute on function public.reserve_zomi_speech_submission(uuid,text,text,text,integer,text,text)
to service_role;

create or replace function public.reserve_zomi_speech_submission(
  p_id uuid, p_audio_sha256 text, p_object_path text, p_mime_type text, p_audio_bytes integer
) returns text
language sql security invoker set search_path = ''
as $$
  select public.reserve_zomi_speech_submission(
    p_id, p_audio_sha256, p_object_path, p_mime_type, p_audio_bytes,
    'zomi-speech-training-v1', null
  );
$$;

notify pgrst, 'reload schema';
