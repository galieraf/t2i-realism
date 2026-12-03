# Hosting hand-off — public launch still pending

For shared CMP hosting with working Python CGI, use [deploy/CGI.md](deploy/CGI.md)
instead of the dedicated Gunicorn/nginx setup below. Its gateway supports the
`/~galieraf/index.cgi/` subpath; host permissions and private storage still need
verification on the web execution host.

Checked on 2026-11-03: execution host `login4.rci.cvut.cz`, Rocky Linux 8.10;
project/home is NFS (`rcidata:/ifs/home/...`). Python 3.12 is available in the project
venv, while system Python is 3.6. No nginx/Caddy/httpd configuration was found at
the usual `/etc` locations. The user systemd bus is unavailable in this session.
No approved public hostname, service VM, HTTPS certificate or persistent system
service allocation is established. Secrets and private SSH/config files were not
read; no foreign processes or system services were stopped.

The local MOTD prohibits CPU/memory-intensive jobs on login nodes. It does not
authorize a persistent public HTTP service. A login or Slurm compute allocation
is therefore **not assumed to be an approved public host**. All test HTTP servers
were short-lived loopback listeners with disposable databases. No tunnel or VPN
link is presented as a public deployment.

Public RCI hosting/VM permission could not be established from available docs.
FEL SVTI explicitly lists virtual servers and webhosting, with support through
[the institutional service desk](https://svti.fel.cvut.cz/cz/sluzby.html).
This is a route to request hosting, not confirmation of an existing allocation.
The central [CTU webhosting page](https://ist.cvut.cz/nase-sluzby/webhosting/)
says new projects are temporarily suspended, so do not assume this fallback is
available either. The similarly named CIIRC cluster docs are not used as proof
of RCI hosting permission.

## Information required from the administrator

Please provision or identify an **approved service VM/node**, and confirm:

1. Hostname and normal deployment account/access method; permission for a small
   anonymous research survey to run continuously outside Slurm/login sessions.
2. Public DNS name and inbound HTTPS (443) accessible from outside CTU without
   VPN/login; HTTPS termination and certificate renewal owner. Port 8080 should
   remain loopback-only; port 80 is optional for redirect/certificate management.
3. Persistent local/block disk for `/var/lib/image-study` and private off-host
   backups. The live SQLite database must not be on NFS/shared home storage.
4. A dedicated unprivileged service account and systemd service/timer installation,
   or the administrator's equivalent managed process service.

Suggested size: 1 vCPU, 1 GB RAM, at least 2 GB application/data capacity in addition
to the OS. Prepared assets are about 143 MiB; no GPU or model runtime is needed.
No participant accounts are required by this application. If institutional hosting
requires authentication, confirm whether an anonymous public service is available
before distributing the pilot link.

## Install on the approved host

The following are administrator actions, not commands already run on the cluster.
Use a dedicated HTTPS hostname at `/` (subpath hosting is not configured).

1. Verify the private release archive's `.sha256` sidecar and extract under
   `/opt/image-study`. Keep the source and private manifests out of any web root.
2. Provide Python 3.12, create `/opt/image-study/venv`, and install the pinned
   `human_study/online/requirements-runtime.txt`. Pillow/models are unnecessary
   on the host because the bundle already contains prepared PNGs.
3. Create account `image-study`, and private persistent directory
   `/var/lib/image-study` (owner `image-study:image-study`, mode 0700).
   Application files should be root-owned/read-only to the service account.
4. Copy `deploy/image-study.conf.example` to `/etc/image-study.conf`; set the exact
   external origin, e.g. `https://study.your-approved-domain`, and database path.
   No trailing slash in the origin. This configuration contains no app password.
5. Install `deploy/image-study.service` and the backup service/timer under
   `/etc/systemd/system/`. Review paths and hardening for the chosen OS.
6. Configure nginx from `deploy/nginx.conf.example`, replace hostname and TLS
   paths, provision certificates and renewal, run `nginx -t`, then reload nginx.
   Proxy all paths through the application allowlist. Do not expose the repo with
   `root`/`alias`. IP rate limits protect capacity and do not identify people;
   keep sufficient burst allowance for shared school connections.
7. Run `systemctl daemon-reload`, then
   `systemctl enable --now image-study.service image-study-backup.timer`.
   The system services survive SSH disconnects and reboot. Arrange off-host
   private backup transfer, monitoring and disk-space checks.

Gunicorn is pinned to 26.2.0, with one process and four threads. SQLite serializes
short write transactions; this is adequate for the intended ~200-person pilot.
See [Gunicorn's official package](https://pypi.org/project/gunicorn/) for runtime
requirements. The bundled `server.py` loopback server is for preview/tests;
production uses Gunicorn behind nginx.

## Mandatory checks on the actual public hostname

Before sharing the link, repeat the full pilot lifecycle from an external network:
HTTPS, no SSH/VPN/login, start, immediate A/B save, leave unfinished, reload,
change an answer, finish, optional feedback, repeat with a new sample. Confirm
HTTP `/api/export`, `/sample_manifest.json`, `/data/study.json`, `/server.py` and
DB paths return 404. Confirm the cookie has Secure/HttpOnly/SameSite and the UI
has no mixed content. Verify browser outage/retry on that origin too.

As the service owner, export results to a private file, confirm both attempts and
revision history, trigger the backup service, restore a snapshot into a separate
validation database and compare exports. Restart `image-study.service`, then
verify the existing browser resumes the same attempt. Confirm backup timer and
certificate renewal are monitored. The localhost tests already exercise these
application behaviors, but cannot establish DNS, firewall, TLS or target-host
systemd operation.

No public URL can honestly be supplied until these hosting details and checks
are completed. The prepared archive can be deployed without access to model files,
original photos, source score tables or this cluster's Python environments.
