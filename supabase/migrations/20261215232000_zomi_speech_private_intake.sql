insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('zomi-speech-intake', 'zomi-speech-intake', false, 4194304,
        array['audio/webm', 'audio/mp4', 'audio/ogg', 'audio/aac', 'audio/wav']);

create policy "Zomi Speech intake is server only" on storage.objects
as restrictive for all to anon, authenticated
using (bucket_id <> 'zomi-speech-intake')
with check (bucket_id <> 'zomi-speech-intake');

create table public.zomi_speech_submissions (
  id uuid primary key,
  consent_version text not null check (consent_version = 'zomi-speech-training-v1'),
  audio_sha256 text not null check (audio_sha256 ~ '^[0-9a-f]{64}$'),
  object_path text not null unique,
  mime_type text not null check (mime_type in ('audio/webm', 'audio/mp4', 'audio/ogg', 'audio/aac', 'audio/wav')),
  audio_bytes integer not null check (audio_bytes between 24 and 4194304),
  created_at timestamptz not null default now(),
  received_at timestamptz,
  review_status text not null default 'pending' check (review_status in ('pending', 'accepted', 'rejected'))
);

alter table public.zomi_speech_submissions enable row level security;
revoke all on public.zomi_speech_submissions from public, anon, authenticated;
grant select, insert, update on public.zomi_speech_submissions to service_role;

create function public.reserve_zomi_speech_submission(
  p_id uuid, p_audio_sha256 text, p_object_path text, p_mime_type text, p_audio_bytes integer
) returns text
language plpgsql security invoker set search_path = ''
as $$
declare
  prior public.zomi_speech_submissions%rowtype;
begin
  perform pg_catalog.pg_advisory_xact_lock(97042011);
  select * into prior from public.zomi_speech_submissions where id = p_id;
  if found then
    if prior.audio_sha256 <> p_audio_sha256 or prior.object_path <> p_object_path then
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
    (id, consent_version, audio_sha256, object_path, mime_type, audio_bytes)
  values
    (p_id, 'zomi-speech-training-v1', p_audio_sha256, p_object_path, p_mime_type, p_audio_bytes);
  return 'reserved';
end;
$$;

revoke all on function public.reserve_zomi_speech_submission(uuid,text,text,text,integer)
from public, anon, authenticated;
grant execute on function public.reserve_zomi_speech_submission(uuid,text,text,text,integer)
to service_role;
