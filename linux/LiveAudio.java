package borabrawl.audio;

import android.app.NotificationManager.Policy;
import android.os.IBinder;
import java.lang.reflect.Method;

/** Android shell helper for a media-only DND policy and the virtual audio output. */
public final class LiveAudio {
    private static final String SHELL = "com.android.shell";
    private static final int MEDIA = Policy.PRIORITY_CATEGORY_MEDIA;

    public static void main(String[] args) {
        try {
            run(args);
        } catch (Exception error) {
            System.err.println(error.getMessage());
            System.exit(1);
        }
    }

    private static void run(String[] args) throws Exception {
        Class<?> services = Class.forName("android.os.ServiceManager");
        IBinder endpoint = (IBinder) services.getMethod("getService", String.class)
                .invoke(null, "notification");
        Class<?> stub = Class.forName("android.app.INotificationManager$Stub");
        Object manager = stub.getMethod("asInterface", IBinder.class).invoke(null, endpoint);
        Class<?> type = Class.forName("android.app.INotificationManager");
        Method getPolicy = type.getMethod("getNotificationPolicy", String.class);
        Policy current = (Policy) getPolicy.invoke(manager, SHELL);
        Policy effective = (Policy) type.getMethod("getConsolidatedNotificationPolicy").invoke(manager);
        int flags = Policy.class.getField("state").getInt(effective);
        int zen = (Integer) type.getMethod("getZenMode").invoke(manager);

        switch (args[0]) {
            case "inspect":
                if (flags != 0 || zen != 2) {
                    throw new IllegalStateException("Expected total silence without bypass channels");
                }
                break;
            case "media":
            case "restore":
                if (zen != 2) {
                    throw new IllegalStateException("Expected total silence before changing categories");
                }
                int categories = args[0].equals("media") ? MEDIA : Integer.parseInt(args[1]);
                // -1 preserves the user's visual interruption preferences.
                Policy next = new Policy(categories, current.priorityCallSenders,
                        current.priorityMessageSenders, -1, current.priorityConversationSenders);
                type.getMethod("setNotificationPolicy", String.class, Policy.class)
                        .invoke(manager, SHELL, next);
                current = (Policy) getPolicy.invoke(manager, SHELL);
                if (current.priorityCategories != categories) {
                    throw new IllegalStateException("Android rejected the audio categories");
                }
                break;
            case "gain":
                if (zen != 1 || effective.priorityCategories != MEDIA || flags != 0) {
                    throw new IllegalStateException("Expected only media to bypass Do Not Disturb");
                }
                setRemoteVolume(Integer.parseInt(args[1]));
                break;
            default:
                throw new IllegalArgumentException("Unknown command");
        }
        System.out.println(current.priorityCategories);
    }

    private static void setRemoteVolume(int level) throws Exception {
        Class<?> audio = Class.forName("android.media.AudioSystem");
        int music = audio.getField("STREAM_MUSIC").getInt(null);
        int remote = audio.getField("DEVICE_OUT_REMOTE_SUBMIX").getInt(null);
        int speaker = audio.getField("DEVICE_OUT_SPEAKER").getInt(null);
        int earpiece = audio.getField("DEVICE_OUT_EARPIECE").getInt(null);
        Method read = audio.getMethod("getStreamVolumeIndex", int.class, int.class);
        int route = (Integer) audio.getMethod("getDevicesForStream", int.class).invoke(null, music);
        if (route != remote || (Integer) read.invoke(null, music, speaker) != 0
                || (Integer) read.invoke(null, music, earpiece) != 0) {
            throw new IllegalStateException("Expected exclusive USB audio and muted phone outputs");
        }
        Method set = audio.getMethod("setStreamVolumeIndexAS", int.class, int.class, int.class);
        if ((Integer) set.invoke(null, music, level, remote) != 0
                || (Integer) read.invoke(null, music, remote) != level
                || (Integer) read.invoke(null, music, speaker) != 0
                || (Integer) read.invoke(null, music, earpiece) != 0) {
            throw new IllegalStateException("Android did not confirm safe virtual output volume");
        }
    }
}
