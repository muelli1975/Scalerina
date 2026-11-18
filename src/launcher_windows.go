package main

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"unsafe"
)

var (
	kernel        = syscall.NewLazyDLL("kernel32.dll")
	createMutex   = kernel.NewProc("CreateMutexW")
	messageBox    = syscall.NewLazyDLL("user32.dll").NewProc("MessageBoxW")
	alreadyExists = syscall.Errno(183)
)

func show(message string, flags uintptr) {
	text, _ := syscall.UTF16PtrFromString(message)
	title, _ := syscall.UTF16PtrFromString("Scalerina")
	messageBox.Call(0, uintptr(unsafe.Pointer(text)), uintptr(unsafe.Pointer(title)), flags)
}

func main() {
	executable, err := os.Executable()
	if err != nil {
		show("Der Programmordner konnte nicht ermittelt werden.", 0x10)
		return
	}
	folder := filepath.Dir(executable)
	key := sha256.Sum256([]byte(strings.ToLower(folder)))
	name, _ := syscall.UTF16PtrFromString(fmt.Sprintf("Local\\Scalerina-%x", key))
	handle, _, mutexErr := createMutex.Call(0, 0, uintptr(unsafe.Pointer(name)))
	if handle == 0 {
		show("Scalerina konnte nicht gestartet werden.", 0x10)
		return
	}
	defer syscall.CloseHandle(syscall.Handle(handle))
	if errors.Is(mutexErr, alreadyExists) {
		show("Scalerina ist bereits geöffnet.", 0x40)
		return
	}

	internal := filepath.Join(folder, "_internal")
	python := filepath.Join(internal, "runtime", "python", "pythonw.exe")
	script := filepath.Join(internal, "app.py")
	if _, err := os.Stat(python); err != nil {
		show("Die Programmdateien fehlen. Bitte die ZIP vollständig entpacken.", 0x10)
		return
	}
	if _, err := os.Stat(script); err != nil {
		show("Die Programmdateien fehlen. Bitte die ZIP vollständig entpacken.", 0x10)
		return
	}
	cmd := exec.Command(python, "-E", "-s", "-B", script)
	cmd.Dir = folder
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	if err := cmd.Run(); err != nil {
		show("Scalerina konnte nicht starten. Details stehen, soweit verfügbar, in logs\\Start.log.", 0x10)
	}
}
