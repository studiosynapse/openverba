"use client";

import { useSidebar } from "@/components/Sidebar/SidebarProvider";
import { useAppNavigate } from "@/hooks/useAppNavigate";




export const useNavigation = (meetingId: string, meetingTitle: string) => {
    const router = useAppNavigate();
    const { setCurrentMeeting } = useSidebar();

    const handleNavigation = () => {
        setCurrentMeeting({ id: meetingId, title: meetingTitle });
        router.push(`/meeting-details?id=${meetingId}`);
    };

    return handleNavigation;
};
