import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface LearnCustomWordsProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const LearnCustomWords: React.FC<LearnCustomWordsProps> = React.memo(
  ({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const enabled = getSetting("learn_custom_words") ?? true;

    return (
      <ToggleSwitch
        checked={enabled}
        onChange={(enabled) => updateSetting("learn_custom_words", enabled)}
        isUpdating={isUpdating("learn_custom_words")}
        label={t("settings.advanced.learnCustomWords.title")}
        description={t("settings.advanced.learnCustomWords.description")}
        descriptionMode={descriptionMode}
        grouped={grouped}
      />
    );
  },
);
