import { Check, X } from "lucide-react";
import type React from "react";
import { useState } from "react";
import { validateProjectName } from "../../lib/projectName";
import { useProjectStore } from "../../store/useProjectStore";

interface RenameProjectControlProps {
  projectId: string;
  onClose: () => void;
  disabled?: boolean;
}

/** 顶部栏与启动器共用的内联重命名控件。 */
export const RenameProjectControl: React.FC<RenameProjectControlProps> = ({
  projectId,
  onClose,
  disabled = false,
}) => {
  const renameProject = useProjectStore((s) => s.renameProject);
  const projectList = useProjectStore((s) => s.projectList);
  const [value, setValue] = useState(projectId);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    if (busy || disabled) return;
    const invalid = validateProjectName(value, projectId, projectList);
    if (invalid) {
      setError(invalid);
      return;
    }
    setBusy(true);
    const ok = await renameProject(projectId, value.trim());
    setBusy(false);
    if (ok) {
      onClose();
    } else {
      setError(useProjectStore.getState().error ?? "重命名失败");
    }
  };

  return (
    <div className="flex items-center justify-end gap-1">
      <input
        autoFocus
        value={value}
        maxLength={64}
        spellCheck={false}
        aria-label="新项目名"
        title={error ?? "仅允许字母、数字、下划线或连字符（1~64 位）"}
        disabled={busy || disabled}
        onChange={(e) => {
          setValue(e.target.value);
          setError(null);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            void submit();
          } else if (e.key === "Escape") {
            e.preventDefault();
            onClose();
          }
        }}
        className={`h-6 w-36 rounded-[4px] border bg-[#181818] px-1.5 font-mono text-[11px] text-primary outline-none focus:border-[#3A6EA5] disabled:opacity-50 ${
          error ? "border-status-error/60" : "border-white/[0.12]"
        }`}
      />
      <button
        type="button"
        disabled={busy || disabled}
        title="确认重命名"
        aria-label="确认重命名"
        onClick={() => void submit()}
        className="flex h-6 w-6 items-center justify-center rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] text-secondary transition-colors hover:text-status-ready disabled:opacity-40"
      >
        <Check className="h-3 w-3" strokeWidth={1.8} />
      </button>
      <button
        type="button"
        disabled={busy}
        title="取消"
        aria-label="取消重命名"
        onClick={onClose}
        className="flex h-6 w-6 items-center justify-center rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] text-secondary transition-colors hover:text-primary disabled:opacity-40"
      >
        <X className="h-3 w-3" strokeWidth={1.8} />
      </button>
    </div>
  );
};
