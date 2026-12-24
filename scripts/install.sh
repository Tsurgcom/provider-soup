#!/bin/sh
# Install provider-soup for the current user from its GitHub releases.
#
#   curl -fsSL https://github.com/Tsurgcom/provider-soup/releases/latest/download/install.sh | sh
#
# PROVIDER_SOUP_VERSION  a version such as 0.1.0; the newest when unset
# PROVIDER_SOUP_PREFIX   where the program goes; ~/.local/bin when unset

set -eu

die() {
	echo "install.sh: $*" >&2
	exit 1
}

install_completions() {
	[ -n "${HOME:-}" ] || return 0
	case ${SHELL:-} in
	*/bash)
		shell=bash
		dest=${XDG_DATA_HOME:-$HOME/.local/share}/bash-completion/completions/provider-soup
		;;
	*/fish)
		shell=fish
		dest=${XDG_CONFIG_HOME:-$HOME/.config}/fish/completions/provider-soup.fish
		;;
	*) return 0 ;;
	esac
	"$prefix/provider-soup" completions "$shell" >"$tmp/completions" 2>/dev/null || return 0
	grep -q '^ *complete ' "$tmp/completions" || return 0
	mkdir -p "${dest%/*}" 2>/dev/null || return 0
	cp "$tmp/completions" "$dest" 2>/dev/null || return 0
	echo "Installed Tab completion for $shell in $dest"
}

restart_service() {
	unit=${XDG_CONFIG_HOME:-${HOME:-}/.config}/systemd/user/provider-soup.service
	agent=${HOME:-}/Library/LaunchAgents/com.borril.provider-soup.plist
	mark="Written by provider-soup enable"
	if [ "$os" = linux ] && grep -q "$mark" "$unit" 2>/dev/null; then
		systemctl --user try-restart provider-soup.service >/dev/null 2>&1 && return 0
	elif [ "$os" = macos ] && grep -q "$mark" "$agent" 2>/dev/null; then
		launchctl list com.borril.provider-soup 2>/dev/null | grep -q '"PID"' || return 0
		launchctl kickstart -k "gui/$(id -u)/com.borril.provider-soup" >/dev/null 2>&1 && return 0
	fi
	echo "If provider-soup is running, restart it to use this version: provider-soup stop, then provider-soup start"
}

main() {
	releases=${PROVIDER_SOUP_RELEASES_URL:-https://github.com/Tsurgcom/provider-soup/releases}
	prefix=${PROVIDER_SOUP_PREFIX:-${HOME:?HOME is not set}/.local/bin}
	version=${PROVIDER_SOUP_VERSION:-}

	case $(uname -s) in
	Linux) os=linux ;;
	Darwin) os=macos ;;
	*) die "there are builds for Linux and macOS only" ;;
	esac
	case $(uname -m) in
	x86_64 | amd64) arch=amd64 ;;
	aarch64 | arm64) arch=arm64 ;;
	*) die "there is no build for $(uname -m)" ;;
	esac
	if [ "$os" = macos ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = 1 ]; then
		arch=arm64
	fi

	for tool in curl tar awk; do
		command -v "$tool" >/dev/null 2>&1 || die "$tool is required"
	done
	if command -v sha256sum >/dev/null 2>&1; then
		sum="sha256sum"
	elif command -v shasum >/dev/null 2>&1; then
		sum="shasum -a 256"
	else
		die "sha256sum or shasum is required"
	fi

	if [ -n "$version" ]; then
		from="$releases/download/v${version#v}"
	else
		from="$releases/latest/download"
	fi
	archive=provider-soup-$os-$arch.tar.gz

	tmp=$(mktemp -d)
	trap 'rm -rf "$tmp"' EXIT
	trap 'exit 1' HUP INT TERM
	curl -fsSL "$from/$archive" -o "$tmp/$archive" || die "could not download $from/$archive"
	curl -fsSL "$from/SHA256SUMS" -o "$tmp/SHA256SUMS" || die "could not download $from/SHA256SUMS"

	expected=$(awk -v name="$archive" '$2 == name { print $1 }' "$tmp/SHA256SUMS")
	actual=$($sum "$tmp/$archive" | awk '{ print $1 }')
	[ -n "$expected" ] && [ "$expected" = "$actual" ] || die "$archive does not match its checksum; nothing was installed"

	tar -xzf "$tmp/$archive" -C "$tmp" provider-soup
	chmod 755 "$tmp/provider-soup"
	installed=$("$tmp/provider-soup" --version) || die "the program does not run here; nothing was installed"
	mkdir -p "$prefix"
	updating=
	[ ! -e "$prefix/provider-soup" ] || updating=yes
	cp "$tmp/provider-soup" "$prefix/.provider-soup.new"
	mv -f "$prefix/.provider-soup.new" "$prefix/provider-soup"

	echo "Installed $installed in $prefix"
	install_completions || true
	[ -z "$updating" ] || restart_service || true
	case ":$PATH:" in
	*":$prefix:"*) ;;
	*) echo "Add $prefix to your PATH to run it by name." ;;
	esac
	echo "Connect a provider with: provider-soup connect"
}

main
